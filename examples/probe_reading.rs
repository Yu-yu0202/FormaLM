use std::path::PathBuf;

use burn::module::Module;
use clap::Parser;

use formalm::dataset::logic::LogicSplit;
use formalm::dataset::synthetic::SyntheticTask;
use formalm::evaluation::{
    BatchForward, evaluate_batches, synthetic_layout,
};
use formalm::model::{FormaLMConfig, ForwardMode, TokenInput};

pub mod common;
use common::{
    InferenceArgs,
    JOINT_LOGIC_CHECKPOINT,
    load_checkpoint_with_structure,
    probe_batches,
};

#[derive(Parser)]
struct Cli {
    #[arg(default_value = JOINT_LOGIC_CHECKPOINT)]
    checkpoint: PathBuf,
    #[command(flatten)]
    inference: InferenceArgs,
    /// Use IR input with the specified message-passing rounds.
    #[arg(long)]
    ir_rounds: Option<usize>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let device = cli.inference.backend.device();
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

    let mut tasks = Vec::new();

    for size in [4, 8, 16, 32, 64] {
        tasks.push((
            format!("Recall/{size}"),
            SyntheticTask::AssociativeRecall { pairs: size },
        ));

        tasks.push((
            format!("Chase/{size}"),
            SyntheticTask::PointerChasing {
                nodes: size,
                min_hops: 1,
                max_hops: 1,
            },
        ));
    }

    for operands in [3, 4, 5, 6, 8, 12, 16] {
        for split in [LogicSplit::Train, LogicSplit::HeldOut] {
            tasks.push((
                format!("Logic/{operands}/{split:?}"),
                SyntheticTask::LogicExpression { operands, split },
            ));
        }
    }

    println!("Checkpoint: {}", cli.checkpoint.display());

    println!(
        "{:<22} {:>10} {:>10} {:>10}",
        "Task", "Baseline", "Recurrent", "Delta",
    );

    for (name, task) in tasks {
        let batches = probe_batches(task);
        let layout = synthetic_layout(task);

        let input = |mode| match cli.ir_rounds {
            Some(structural_rounds) => BatchForward::Ir {
                structural_rounds,
                mode,
            },

            None => BatchForward::Tokens {
                layout: Some(&layout),
                mode,
            },
        };

        let baseline = evaluate_batches(
            &model,
            &batches,
            input(ForwardMode::Baseline),
            2,
            &device,
        );

        let recurrent = evaluate_batches(
            &model,
            &batches,
            input(ForwardMode::Recurrent),
            2,
            &device,
        );

        println!(
            "{name:<22} {:>9.2}% {:>9.2}% {:>+9.2}",
            baseline.accuracy * 100.0,
            recurrent.accuracy * 100.0,
            (recurrent.accuracy - baseline.accuracy) * 100.0,
        );
    }
    Ok(())
}
