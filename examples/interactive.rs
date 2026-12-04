use std::io::{self, Write};
use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};
use clap::Parser;

use formalm::encoder::InputSegment;
use formalm::model::{FormaLM, FormaLMConfig, ForwardMode, TokenInput};
use formalm::dataset::ir_adapter::tokens_to_ir;
use formalm::structural_encoder::IrBatch;

pub mod common;
use common::{
    Backend, JOINT_LOGIC_CHECKPOINT, TyingArgs,
    forward_mode, load_checkpoint_with_structure,
};

#[derive(Parser)]
struct Cli {
    #[arg(default_value = JOINT_LOGIC_CHECKPOINT)]
    checkpoint: PathBuf,
    #[arg(value_enum, default_value_t = Backend::Cuda)]
    backend: Backend,
    #[command(flatten)]
    tying: TyingArgs,
    /// Re-read the input before each reasoning step.
    #[arg(long)]
    recurrent: bool,
    /// Use IR input with the specified message-passing rounds.
    #[arg(long)]
    ir_rounds: Option<usize>,
}

fn parse_input(
    input: &str,
    config: &FormaLMConfig,
) -> Result<(Vec<i64>, Vec<InputSegment>), String> {
    let (layout_str, tokens_str) = match input.split_once('|') {
        Some((layout, tokens)) => (Some(layout), tokens),
        None => (None, input),
    };

    let tokens: Vec<i64> = tokens_str
        .split_whitespace()
        .map(|s| s.parse::<i64>().map_err(|_| format!("Invalid token: {s}")))
        .collect::<Result<_, _>>()?;

    if tokens.is_empty() {
        return Err("Empty token sequence".into());
    }

    if tokens.len() > config.max_seq_len {
        return Err("Sequence is too long".into());
    }

    if let Some(token) = tokens
        .iter()
        .find(|&&token| !(0..config.vocab_size as i64).contains(&token))
    {
        return Err(format!("Token out of range: {token}"));
    }

    let Some(layout_str) = layout_str else {
        let len = tokens.len();

        return Ok((tokens, vec![InputSegment::Ordered(len)]));
    };

    let mut layout = Vec::new();
    let mut remaining = tokens.len();

    for segment in layout_str.split_whitespace() {
        let (count_str, is_pair) = if let Some(count) = segment.strip_prefix('o') {
            (count, false)
        } else if let Some(count) = segment.strip_prefix('p') {
            (count, true)
        } else {
            return Err(format!("Invalid segment: {segment}"));
        };

        let count = count_str
            .parse::<usize>()
            .map_err(|_| format!("Invalid segment: {segment}"))?;

        if count == 0 || count > tokens.len() {
            return Err(format!("Invalid segment size: {count}"));
        }

        let segment = if is_pair {
            InputSegment::UnorderedPairs(count)
        } else {
            InputSegment::Ordered(count)
        };

        remaining = remaining
            .checked_sub(segment.token_len())
            .ok_or("Layout exceeds token count")?;

        layout.push(segment);
    }

    if remaining != 0 {
        return Err("Layout does not match token count".into());
    }

    Ok((tokens, layout))
}

fn token_name(token: i64) -> String {
    match token {
        0 => "RECALL".into(),
        1 => "CHASE".into(),
        2 => "QUERY".into(),
        3 => "LOGIC".into(),
        4 => "FALSE".into(),
        5 => "TRUE".into(),
        6 => "AND".into(),
        7 => "OR".into(),
        8 => "XOR".into(),

        16..=79 => format!("NODE({})", token - 16),
        80..=143 => format!("VALUE({})", token - 80),
        144..=159 => format!("HOPS({})", token - 143),

        _ => format!("TOKEN({token})"),
    }
}

fn predict(
    model: &FormaLM,
    tokens: Vec<i64>,
    layout: &[InputSegment],
    iterations: usize,
    device: &Device,
    mode: ForwardMode,
    ir_rounds: Option<usize>,
) -> Result<Vec<(i64, f32)>, String> {
    let logits = match ir_rounds {
        Some(rounds) => {
            let graph = tokens_to_ir(&tokens)
                .map_err(|error| error.to_string())?;

            let batch = IrBatch::from_graphs(&[graph]);

            model.forward_ir_with_mode(
                &batch,
                rounds,
                iterations,
                mode,
            )
        }

        None => {
            let seq_len = tokens.len();

            let input = Tensor::<2, Int>::from_data(
                TensorData::new(tokens, [1, seq_len]),
                device,
            );

            mode.forward(
                model,
                input,
                Some(layout),
                iterations,
            )
        }
    };

    let probabilities = softmax(logits, 1).to_data();
    let probabilities = probabilities.as_slice::<f32>().unwrap();

    let mut predictions: Vec<_> = probabilities
        .iter()
        .copied()
        .enumerate()
        .map(|(id, probability)| (id as i64, probability))
        .collect();

    predictions.sort_unstable_by(
        |a, b| b.1.total_cmp(&a.1),
    );

    predictions.truncate(5);

    Ok(predictions)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let device = cli.backend.device();
    let mode = forward_mode(cli.recurrent);
    let config = FormaLMConfig::default();

    let token_input = if cli.ir_rounds.is_some() {
        TokenInput::Flat
    } else {
        TokenInput::Layout
    };

    let (model, tied_output) = load_checkpoint_with_structure(
        &cli.checkpoint,
        &config,
        token_input,
        &cli.tying,
        &device,
        cli.ir_rounds.is_some(),
    )?;

    println!("Structural rounds: {:?}", cli.ir_rounds);

    let mut iterations = 2;

    println!("FormaLM Interactive Inference");
    println!("Checkpoint: {}", cli.checkpoint.display());
    println!("Parameters: {}", model.num_params());
    println!("Backend: {}", cli.backend);
    println!("Tied output: {tied_output}");
    println!("Forward mode: {mode:?}");
    println!("Type :help for commands.");

    let mut line = String::new();

    loop {
        print!("formalm> ");
        io::stdout().flush()?;

        line.clear();

        if io::stdin().read_line(&mut line)? == 0 {
            break;
        }

        let input = line.trim();

        match input {
            "" => continue,
            ":quit" | ":exit" => break,
            ":help" => {
                println!("Commands:");
                println!("  :k <iterations>");
                println!("  :help");
                println!("  :quit");
                println!();
                println!("Input:");
                println!("  <tokens>");
                println!("  <layout> | <tokens>");
                println!();
                println!("Layout:");
                println!("  oN: Ordered(N)");
                println!("  pN: UnorderedPairs(N)");
                continue;
            }
            _ => {}
        }

        if let Some(value) = input.strip_prefix(":k ") {
            match value.trim().parse::<usize>() {
                Ok(k) if k <= 64 => {
                    iterations = k;
                    println!("Reasoning iterations: {k}");
                }
                _ => {
                    println!("Expected iterations in 0..=64");
                }
            }

            continue;
        }

        let (tokens, layout) = match parse_input(input, &config) {
            Ok(value) => value,
            Err(error) => {
                println!("Error: {error}");
                continue;
            }
        };

        let predictions = match predict(
            &model,
            tokens,
            &layout,
            iterations,
            &device,
            mode,
            cli.ir_rounds,
        ) {
            Ok(predictions) => predictions,
            Err(error) => {
                println!("Error: {error}");
                continue;
            }
        };

        let (id, _) = predictions[0];

        println!("Prediction: {id} ({})", token_name(id));
        println!("Top 5:");

        for (id, probability) in predictions {
            println!(
                "  {id:>3} {:<16} {:>7.2}%",
                token_name(id),
                probability * 100.0,
            );
        }
    }

    Ok(())
}
