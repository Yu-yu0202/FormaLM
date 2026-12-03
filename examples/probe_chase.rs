use std::env;

use burn::module::Module;
use burn::tensor::Device;

use rand::{SeedableRng, rngs::StdRng};

use formalm::dataset::synthetic::{
    Batch,
    SyntheticTask,
};
use formalm::model::{FormaLM, FormaLMConfig};
use formalm::training::evaluate;

fn change_hops(
    mut batch: Batch,
    nodes: usize,
    hops: usize,
) -> Batch {
    assert!((1..nodes).contains(&hops));
    assert_eq!(batch.seq_len, 2 * nodes + 4);

    for (tokens, target) in batch.tokens
        .chunks_exact_mut(batch.seq_len)
        .zip(&mut batch.targets)
    {
        let query = 1 + nodes * 2;
        let mut current = tokens[query + 1];

        for _ in 0..hops {
            current = tokens[1..query]
                .as_chunks::<2>().0.iter()
                .find(|edge| edge[0] == current)
                .unwrap()[1];
        }

        tokens[query + 2] = 143 + hops as i64;
        *target = current;
    }

    batch
}

fn main() {
    let mut args = env::args().skip(1);

    let checkpoint = args.next().expect(
        "Usage: probe_chase <checkpoint> [nodes]",
    );

    let nodes: usize = args.next()
        .map(|s| s.parse().unwrap())
        .unwrap_or(8);

    let device = Device::cuda(0);
    let config = FormaLMConfig::default();

    let model = FormaLM::new(&config, &device)
        .with_structured_chase(&config, &device)
        .try_load_file(&checkpoint)
        .unwrap()
        .valid();

    let mut rng = StdRng::seed_from_u64(44);

    let task = SyntheticTask::PointerChasing {
        nodes,
        min_hops: 1,
        max_hops: 1,
    };

    // 1024 independent graphs and starting nodes.
    let base: Vec<_> = (0..32)
        .map(|_| task.batch(32, &mut rng))
        .collect();

    let iterations = [0, 1, 2, 3, 4, 8];

    print!("{:>5}", "Hops");

    for k in iterations {
        print!("{:>10}", format!("K={k}"));
    }

    println!();

    for hops in 1..=6.min(nodes - 1) {
        let batches: Vec<_> = base.iter()
            .cloned()
            .map(|b| change_hops(b, nodes, hops))
            .collect();

        print!("{hops:>5}");

        for k in iterations {
            let metrics = evaluate(
                &model,
                &batches,
                k,
                &device,
            );

            print!("{:>9.2}%", metrics.accuracy * 100.0);
        }

        println!();
    }
}
