use clap::Parser;
use std::path::PathBuf;

use formalm::dataset::synthetic::SyntheticTask;
use formalm::evaluation::{evaluate_with_mode, synthetic_layout};
use formalm::model::{FormaLMConfig, TokenInput};

pub mod common;
use common::{InferenceArgs, forward_mode, load_checkpoint, probe_batches};

#[derive(Parser)]
struct Cli {
    #[arg(default_value = "checkpoints/joint-cuda-warmstart.bpk")]
    checkpoint: PathBuf,
    #[command(flatten)]
    inference: InferenceArgs,
    /// Re-read the input before each reasoning step.
    #[arg(long)]
    recurrent: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let device = cli.inference.backend.device();
    let mode = forward_mode(cli.recurrent);
    let (model, _) = load_checkpoint(
        &cli.checkpoint,
        &FormaLMConfig::default(),
        TokenInput::Layout,
        &cli.inference.tying,
        &device,
    )?;

    println!("{:>5} {:>12} {:>12}", "Size", "Recall", "Chase");

    for size in [2, 3, 4, 6, 7, 8, 9, 10, 12, 16, 32, 64] {
        print!("{size:>5}");

        let tasks = [
            SyntheticTask::AssociativeRecall { pairs: size },
            SyntheticTask::PointerChasing {
                nodes: size,
                min_hops: 1,
                max_hops: 1,
            },
        ];

        for task in tasks {
            let batches = probe_batches(task);

            let layout = synthetic_layout(task);

            let metrics = evaluate_with_mode(&model, &batches, Some(&layout), 2, &device, mode);

            print!("{:>11.2}%", metrics.accuracy * 100.0);
        }

        println!();
    }
    Ok(())
}
