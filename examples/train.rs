use std::fs;
use std::num::NonZeroUsize;

use burn::module::Module;
use clap::{Parser, ValueEnum};

use formalm::dataset::logic::LogicSplit;
use formalm::dataset::synthetic::SyntheticTask;
use formalm::model::ForwardMode;
use formalm::training::{TrainingConfig, train};

pub mod common;
use common::Backend;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Experiment {
    Smoke,
    Overfit,
    Recall,
    Chase,
    RecallStructured,
    ChaseSingle,
    ChaseMulti,
    ChaseStructured,
    ChaseDouble,
    ChaseTriple,
    JointLogic,
    JointLogicBaseline,
    JointLogicRecurrent,
    JointLogicTied,
    JointLogicSmoke,
    JointLogicIr,
    JointLogicIrSmoke,
    RecallIr,
    ChaseIr,
}

#[derive(Parser)]
struct Cli {
    #[arg(value_enum, default_value_t = Backend::Cuda)]
    backend: Backend,
    #[arg(value_enum, default_value = "recall")]
    experiment: Experiment,
    steps: Option<NonZeroUsize>,
    iterations: Option<usize>,
    init_checkpoint: Option<String>,
    /// Synthetic training seed (random if omitted).
    #[arg(long, env = "TRAIN_SEED")]
    train_seed: Option<u64>,
}

fn experiment_config(experiment: Experiment) -> TrainingConfig {
    use Experiment::*;
    let mut config = TrainingConfig::default();

    match experiment {
        Smoke => {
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

        Overfit => {
            config.overfit = true;
            config.batch_size = 8;
            config.steps = 300;
            config.learning_rate = 1e-3;
            config.weight_decay = 0.0;
            config.eval_interval = 50;
        }

        Recall => {}

        Chase => {
            config.task = SyntheticTask::PointerChasing {
                nodes: 16,
                min_hops: 1,
                max_hops: 4,
            };

            config.steps = 3000;
        }

        RecallStructured => {
            config.structured_pairs = true;
        }

        ChaseSingle | ChaseDouble | ChaseTriple | ChaseMulti | ChaseStructured => {
            let (nodes, max_hops, steps) = match experiment {
                ChaseSingle => (8, 1, 5000),
                ChaseDouble => (8, 2, 5000),
                ChaseTriple => (8, 3, 5000),
                ChaseMulti => (8, 4, 10000),
                ChaseStructured => (16, 4, 10000),
                _ => unreachable!(),
            };
            config.task = SyntheticTask::PointerChasing {
                nodes,
                min_hops: 1,
                max_hops,
            };

            config.structured_pairs = true;
            config.steps = steps;
        }

        JointLogic | JointLogicBaseline | JointLogicRecurrent | JointLogicTied
        | JointLogicSmoke | JointLogicIr | JointLogicIrSmoke => {
            let recall = SyntheticTask::AssociativeRecall { pairs: 4 };

            let chase = SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 1,
            };

            config.joint_tasks = vec![recall, chase];

            config
                .joint_tasks
                .extend((2..=5).map(|operands| SyntheticTask::LogicExpression {
                    operands,
                    split: LogicSplit::Train,
                }));

            config.eval_tasks = config.joint_tasks.clone();

            config.steps = 18000;
            config.eval_interval = 300;

            config.forward_mode = match experiment {
                JointLogicRecurrent | JointLogicTied | JointLogicIr | JointLogicIrSmoke => {
                    ForwardMode::Recurrent
                }

                _ => ForwardMode::Baseline,
            };

            config.tied_output = matches!(
                experiment,
                JointLogicTied | JointLogicIr | JointLogicIrSmoke
            );

            if matches!(experiment, JointLogicIr | JointLogicIrSmoke) {
                config.structural_rounds = Some(2);
            }

            if matches!(experiment, JointLogicSmoke | JointLogicIrSmoke) {
                config.steps = 6;
                config.batch_size = 4;
                config.eval_interval = 1;
                config.eval_batches = 1;
            }
        }

        RecallIr | ChaseIr => {
            let task = match experiment {
                RecallIr => SyntheticTask::AssociativeRecall {
                    pairs: 4,
                },

                ChaseIr => SyntheticTask::PointerChasing {
                    nodes: 8,
                    min_hops: 1,
                    max_hops: 1,
                },

                _ => unreachable!(),
            };

            config.joint_tasks = vec![task];
            config.eval_tasks = vec![task];

            config.steps = 3000;
            config.eval_interval = 300;
            config.forward_mode = ForwardMode::Recurrent;
            config.structural_rounds = Some(2);
            config.tied_output = true;
        }
    }

    config
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let backend = cli.backend;
    let device = backend.device();
    let experiment = cli.experiment.to_possible_value().unwrap();
    let experiment = experiment.get_name();
    let mut config = experiment_config(cli.experiment);
    if let Some(steps) = cli.steps {
        config.steps = steps.get();
    }
    if let Some(iterations) = cli.iterations {
        config.iterations = iterations;
    }
    config.init_checkpoint = cli.init_checkpoint;
    config.train_seed = cli.train_seed.unwrap_or_else(rand::random::<u64>);

    println!("Backend: {backend}");
    println!("Config: {config:#?}");

    let model = train(&config, &device);

    fs::create_dir_all("checkpoints")?;

    let path = format!(
        "checkpoints/{experiment}-{backend}-s{}-k{}.bpk",
        config.steps, config.iterations,
    );

    model.save_file(&path)?;

    println!("Saved model: {path}");
    Ok(())
}
