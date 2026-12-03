use std::{env, fs};

use burn::module::Module;
use burn::tensor::Device;

use formalm::dataset::synthetic::SyntheticTask;
use formalm::training::{TrainingConfig, train};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    let backend = args.first()
        .map(String::as_str)
        .unwrap_or("cuda");

    let experiment = args.get(1)
        .map(String::as_str)
        .unwrap_or("recall");

    let device = match backend {
        "cpu" => Device::flex(),
        "cuda" => Device::cuda(0),
        _ => panic!("Unknown backend: {backend}"),
    };

    let mut config = TrainingConfig::default();

    match experiment {
        "smoke" => {
            config.model.hidden_dim = 16;
            config.model.num_heads = 2;
            config.model.num_slots = 4;
            config.model.intermediate_dim = 32;

            config.batch_size = 4;
            config.steps = 2;
            config.iterations = 1;
            config.eval_interval = 1;
            config.eval_batches = 1;
        }

        "overfit" => {
            config.overfit = true;
            config.batch_size = 8;
            config.steps = 300;
            config.learning_rate = 1e-3;
            config.weight_decay = 0.0;
            config.eval_interval = 50;
        }

        "recall" => {
            config.task = SyntheticTask::AssociativeRecall {
                pairs: 4,
            };
        }

        "chase" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 16,
                min_hops: 1,
                max_hops: 4,
            };

            config.steps = 3000;
        }

        "recall-structured" => {
            config.task = SyntheticTask::AssociativeRecall {
                pairs: 4,
            };

            config.structured_pairs = true;
        }

        "chase-single" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 1,
            };

            config.structured_pairs = true;
            config.steps = 5000;
        }

        "chase-multi" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 4,
            };

            config.structured_pairs = true;
            config.steps = 10000;
        }

        "chase-structured" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 16,
                min_hops: 1,
                max_hops: 4,
            };

            config.structured_pairs = true;
            config.steps = 10000;
        }

        "chase-double" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 2,
            };

            config.structured_pairs = true;
            config.steps = 5000;
        }

        "chase-triple" => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 3,
            };

            config.structured_pairs = true;
            config.steps = 5000;
        }

        "joint" | "joint-smoke" => {
            config.joint_tasks = vec![
                SyntheticTask::AssociativeRecall {
                    pairs: 4,
                },
                SyntheticTask::PointerChasing {
                    nodes: 8,
                    min_hops: 1,
                    max_hops: 1,
                },
            ];

            config.steps = 10000;

            if experiment == "joint-smoke" {
                config.steps = 4;
                config.batch_size = 4;
                config.eval_interval = 1;
                config.eval_batches = 1;
            }
        }

        _ => panic!("Unknown experiment: {experiment}"),
    }

    if let Some(steps) = args.get(2) {
        config.steps = steps.parse().expect("Invalid steps");
    }

    if let Some(iterations) = args.get(3) {
        config.iterations = iterations.parse()
            .expect("Invalid iterations");
    }

    config.init_checkpoint = args.get(4).cloned();
    config.train_seed = env::var("TRAIN_SEED")
        .ok()
        .map(|s| s.parse::<u64>().expect("Invalid TRAIN_SEED"))
        .unwrap_or_else(rand::random::<u64>);

    println!("Backend: {backend}");
    println!("Config: {config:#?}");

    let model = train(&config, &device);

    fs::create_dir_all("checkpoints").unwrap();

    let path = format!(
        "checkpoints/{experiment}-{backend}-s{}-k{}.bpk",
        config.steps,
        config.iterations,
    );

    model.save_file(&path).expect("Failed to save model");

    println!("Saved model: {path}");
}
