use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::Device;
use clap::Parser;

use formalm::dataset::logic::{FALSE, LOGIC, LogicOp, TRUE};
use formalm::dataset::synthetic::{Batch, Sample};
use formalm::encoder::InputSegment;
use formalm::evaluation::{
    BatchForward, evaluate_batches,
};
use formalm::model::{
    FormaLM, FormaLMConfig, TokenInput,
};

pub mod common;
use common::{
    InferenceArgs,
    forward_mode,
    load_checkpoint_with_structure,
};

#[derive(Parser)]
struct Cli {
    checkpoint: PathBuf,
    #[command(flatten)]
    inference: InferenceArgs,
    /// Re-read the input before each reasoning step.
    #[arg(long)]
    recurrent: bool,
    /// Use IR input with the specified message-passing rounds.
    #[arg(long)]
    ir_rounds: Option<usize>,
}

const KEYS: usize = 4;

fn value(mask: u8, index: usize) -> bool {
    mask & (1 << index) != 0
}

fn bool_token(value: bool) -> i64 {
    if value { TRUE } else { FALSE }
}

fn node_token(index: usize) -> i64 {
    16 + index as i64
}

fn relation_prefix(header: i64, mask: u8, value_base: i64) -> Vec<i64> {
    let mut tokens = vec![header];

    for index in 0..KEYS {
        tokens.extend([node_token(index), value_base + value(mask, index) as i64]);
    }

    tokens.push(2); // QUERY

    tokens
}

fn evaluate_cases(
    name: &str,
    model: &FormaLM,
    cases: &[Sample],
    input: BatchForward<'_>,
    labels: [i64; 2],
    device: &Device,
) {
    let seq_len = cases[0].tokens.len();
    let mut accuracies = [0.0; 2];

    for (index, target) in labels.into_iter().enumerate() {
        let selected: Vec<_> = cases
            .iter()
            .filter(|sample| sample.target == target)
            .collect();

        assert!(!selected.is_empty());

        let batches: Vec<_> = selected
            .chunks(32)
            .map(|chunk| {
                Batch::from_rows(
                    seq_len,
                    chunk.iter().map(
                        |sample| (&sample.tokens, target),
                    ),
                )
            })
            .collect();

        accuracies[index] = evaluate_batches(
            model,
            &batches,
            input,
            2,
            device,
        ).accuracy;
    }

    let balanced =
        (accuracies[0] + accuracies[1]) / 2.0;

    println!(
        "{name:<22} {:>9.2}% {:>9.2}% {:>9.2}% {:>6}",
        accuracies[0] * 100.0,
        accuracies[1] * 100.0,
        balanced * 100.0,
        cases.len(),
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use InputSegment::{Ordered, UnorderedPairs};

    let cli = Cli::parse();
    let device = cli.inference.backend.device();
    let mode = forward_mode(cli.recurrent);
    let token_input = if cli.ir_rounds.is_some() {
        TokenInput::Flat
    } else {
        TokenInput::Layout
    };

    let (model, tied_output) = load_checkpoint_with_structure(
        &cli.checkpoint,
        &FormaLMConfig::default(),
        token_input,
        &cli.inference.tying,
        &device,
        cli.ir_rounds.is_some(),
    )?;

    println!("Structural rounds: {:?}", cli.ir_rounds);

    println!("Parameters: {}", model.num_params());
    println!("Tied output: {tied_output}");
    println!("Forward mode: {mode:?}");

    let mut standard_recall = Vec::new();
    let mut boolean_recall = Vec::new();
    let mut pure_logic = Vec::new();
    let mut embedded_logic = Vec::new();
    let mut combined_logic = Vec::new();
    let mut combined_recall = Vec::new();

    for mask in 0u8..16 {
        for a in 0..KEYS {
            let lhs = value(mask, a);

            // Standard Recall
            let mut tokens = relation_prefix(0, mask, 80);
            tokens.push(node_token(a));

            standard_recall.push(Sample {
                tokens,
                target: 80 + lhs as i64,
            });

            // Boolean Recall
            let mut tokens = relation_prefix(0, mask, FALSE);
            tokens.push(node_token(a));

            boolean_recall.push(Sample {
                tokens,
                target: bool_token(lhs),
            });

            for b in 0..KEYS {
                if a == b {
                    continue;
                }

                let rhs = value(mask, b);

                for op in [LogicOp::And, LogicOp::Or, LogicOp::Xor] {
                    let target = bool_token(op.apply(lhs, rhs));

                    let literals = [bool_token(lhs), bool_token(rhs), op.token()];

                    let variables = [node_token(a), node_token(b), op.token()];

                    // Pure Logic
                    let mut tokens = vec![LOGIC];
                    tokens.extend(literals);

                    pure_logic.push(Sample { tokens, target });

                    // Embedded Logic
                    let mut tokens = relation_prefix(LOGIC, mask, FALSE);

                    tokens.extend(literals);

                    embedded_logic.push(Sample { tokens, target });

                    // Combined: LOGIC header
                    let mut tokens = relation_prefix(LOGIC, mask, FALSE);

                    tokens.extend(variables);

                    combined_logic.push(Sample { tokens, target });

                    // Combined: RECALL header
                    let mut tokens = relation_prefix(0, mask, FALSE);

                    tokens.extend(variables);

                    combined_recall.push(Sample { tokens, target });
                }
            }
        }
    }

    let recall_layout = [Ordered(1), UnorderedPairs(KEYS), Ordered(2)];

    let logic_layout = [Ordered(4)];

    let combined_layout = [Ordered(1), UnorderedPairs(KEYS), Ordered(4)];

    println!(
        "{:<22} {:>10} {:>10} {:>10} {:>6}",
        "Task", "Low", "High", "Balanced", "N",
    );

    for (name, cases, layout, labels) in [
        (
            "Standard Recall",
            &standard_recall,
            recall_layout.as_slice(),
            [80, 81],
        ),
        (
            "Boolean Recall",
            &boolean_recall,
            recall_layout.as_slice(),
            [FALSE, TRUE],
        ),
        (
            "Pure Logic",
            &pure_logic,
            logic_layout.as_slice(),
            [FALSE, TRUE],
        ),
        (
            "Embedded Logic",
            &embedded_logic,
            combined_layout.as_slice(),
            [FALSE, TRUE],
        ),
        (
            "Combined (LOGIC)",
            &combined_logic,
            combined_layout.as_slice(),
            [FALSE, TRUE],
        ),
        (
            "Combined (RECALL)",
            &combined_recall,
            combined_layout.as_slice(),
            [FALSE, TRUE],
        ),
    ] {
        let input = match cli.ir_rounds {
            Some(structural_rounds) => BatchForward::Ir {
                structural_rounds,
                mode,
            },

            None => BatchForward::Tokens {
                layout: Some(layout),
                mode,
            },
        };

        evaluate_cases(
            name,
            &model,
            cases,
            input,
            labels,
            &device,
        );
    }
    Ok(())
}
