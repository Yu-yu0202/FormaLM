use std::collections::HashSet;
use std::path::PathBuf;

use burn::tensor::{Int, Tensor};
use clap::Parser;

use rand::{SeedableRng, rngs::StdRng};

use formalm::dataset::synthetic::SyntheticTask;
use formalm::model::{FormaLMConfig, TokenInput};

pub mod common;
use common::{InferenceArgs, PROBE_SEED, load_checkpoint};

#[derive(Parser)]
struct Cli {
    /// Recall checkpoint (defaults to the historical structured Recall checkpoint).
    checkpoint: Option<PathBuf>,
    #[command(flatten)]
    inference: InferenceArgs,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let checkpoint = cli.checkpoint.unwrap_or_else(|| {
        let historical = PathBuf::from("checkpoints/recall-structured-cuda-s5000-k2.bpk");
        if historical.exists() {
            historical
        } else {
            PathBuf::from("checkpoints/recall-structured.bpk")
        }
    });
    let device = cli.inference.backend.device();
    let (model, _) = load_checkpoint(
        &checkpoint,
        &FormaLMConfig::default(),
        TokenInput::LegacyRecall,
        &cli.inference.tying,
        &device,
    )?;

    let task = SyntheticTask::AssociativeRecall { pairs: 4 };

    let mut rng = StdRng::seed_from_u64(PROBE_SEED);

    let mut correct = 0;
    let mut in_candidates = 0;
    let mut invariant = 0;
    let mut perfect = 0;

    const CASES: usize = 256;

    for case in 0..CASES {
        let (sample, keys, values) = loop {
            let sample = task.sample(&mut rng);

            let keys = [
                sample.tokens[1],
                sample.tokens[3],
                sample.tokens[5],
                sample.tokens[7],
            ];

            let values = [
                sample.tokens[2],
                sample.tokens[4],
                sample.tokens[6],
                sample.tokens[8],
            ];

            if values.into_iter().collect::<HashSet<_>>().len() == 4 {
                break (sample, keys, values);
            }
        };

        let queries: [[i64; 11]; 4] = std::array::from_fn(|i| {
            let mut tokens: [i64; 11] = sample.tokens.as_slice().try_into().unwrap();

            tokens[10] = keys[i];
            tokens
        });

        let input = Tensor::<2, Int>::from_data(queries, &device);

        let predictions = model
            .forward(input, 2)
            .argmax(1)
            .try_to_vec_as::<i64>()
            .unwrap();

        correct += predictions
            .iter()
            .zip(values)
            .filter(|(p, v)| **p == *v)
            .count();

        in_candidates += predictions.iter().filter(|p| values.contains(p)).count();

        if predictions.iter().all(|&p| p == predictions[0]) {
            invariant += 1;
        }

        if predictions.as_slice() == values.as_slice() {
            perfect += 1;
        }

        if case < 10 {
            println!("expected={values:?} predicted={predictions:?}");
        }
    }

    println!(
        "Accuracy: {:.2}%",
        correct as f64 / (CASES * 4) as f64 * 100.0
    );

    println!(
        "In candidates: {:.2}%",
        in_candidates as f64 / (CASES * 4) as f64 * 100.0
    );

    println!(
        "Query invariant: {:.2}%",
        invariant as f64 / CASES as f64 * 100.0
    );

    println!(
        "Perfect recall: {:.2}%",
        perfect as f64 / CASES as f64 * 100.0
    );
    Ok(())
}
