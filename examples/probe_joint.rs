use burn::module::Module;
use burn::tensor::Device;
use rand::{SeedableRng, rngs::StdRng};

use formalm::dataset::synthetic::SyntheticTask;
use formalm::model::{FormaLM, FormaLMConfig};
use formalm::training::{
    evaluate_with_layout, synthetic_layout,
};

fn main() {
    let device = Device::cuda(0);
    let config = FormaLMConfig::default();

    let model = FormaLM::new(&config, &device)
        .with_structured_input(&config, &device)
        .try_load_file("checkpoints/joint-cuda-s10000-k2.bpk")
        .unwrap()
        .valid();

    println!("{:>5} {:>12} {:>12}", "Size", "Recall", "Chase");

    for size in [2, 3, 4, 6, 7, 8, 9, 10, 12, 16, 32, 64] {
        print!("{size:>5}");

        let tasks = [
            SyntheticTask::AssociativeRecall {
                pairs: size,
            },
            SyntheticTask::PointerChasing {
                nodes: size,
                min_hops: 1,
                max_hops: 1,
            },
        ];

        for task in tasks {
            let mut rng = StdRng::seed_from_u64(44);

            let batches: Vec<_> = (0..32)
                .map(|_| task.batch(32, &mut rng))
                .collect();

            let layout = synthetic_layout(task);

            let metrics = evaluate_with_layout(
                &model,
                &batches,
                Some(&layout),
                2,
                &device,
            );

            print!("{:>11.2}%", metrics.accuracy * 100.0);
        }

        println!();
    }
}
