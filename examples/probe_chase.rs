use clap::Parser;
use std::path::PathBuf;

use formalm::dataset::synthetic::{Batch, SyntheticTask};
use formalm::evaluation::evaluate;
use formalm::model::{FormaLMConfig, TokenInput};

pub mod common;
use common::{InferenceArgs, load_checkpoint, probe_batches};

#[derive(Parser)]
struct Cli {
    checkpoint: PathBuf,
    #[arg(default_value_t = 8, value_parser = clap::value_parser!(u8).range(2..=64))]
    nodes: u8,
    #[command(flatten)]
    inference: InferenceArgs,
}

fn change_hops(mut batch: Batch, nodes: usize, hops: usize) -> Batch {
    assert!((1..nodes).contains(&hops));
    assert_eq!(batch.seq_len, 2 * nodes + 4);

    for (tokens, target) in batch
        .tokens
        .chunks_exact_mut(batch.seq_len)
        .zip(&mut batch.targets)
    {
        let query = 1 + nodes * 2;
        let mut current = tokens[query + 1];

        for _ in 0..hops {
            current = tokens[1..query]
                .as_chunks::<2>()
                .0
                .iter()
                .find(|edge| edge[0] == current)
                .unwrap()[1];
        }

        tokens[query + 2] = 143 + hops as i64;
        *target = current;
    }

    batch
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let nodes = usize::from(cli.nodes);
    let device = cli.inference.backend.device();
    let (model, _) = load_checkpoint(
        &cli.checkpoint,
        &FormaLMConfig::default(),
        TokenInput::LegacyChase,
        &cli.inference.tying,
        &device,
    )?;

    let task = SyntheticTask::PointerChasing {
        nodes,
        min_hops: 1,
        max_hops: 1,
    };

    // 1024 independent graphs and starting nodes.
    let base = probe_batches(task);

    let iterations = [0, 1, 2, 3, 4, 8];

    print!("{:>5}", "Hops");

    for k in iterations {
        print!("{:>10}", format!("K={k}"));
    }

    println!();

    for hops in 1..=6.min(nodes - 1) {
        let batches: Vec<_> = base
            .iter()
            .cloned()
            .map(|b| change_hops(b, nodes, hops))
            .collect();

        print!("{hops:>5}");

        for k in iterations {
            let metrics = evaluate(&model, &batches, k, &device);

            print!("{:>9.2}%", metrics.accuracy * 100.0);
        }

        println!();
    }
    Ok(())
}
