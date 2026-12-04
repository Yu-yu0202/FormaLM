use std::time::Instant;

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, grad_clipping::GradientClippingConfig};
use burn::tensor::Device;

use rand::{SeedableRng, rngs::StdRng};

use crate::dataset::synthetic::{Batch, SyntheticTask};
use crate::encoder::InputSegment;
use crate::evaluation::{BatchForward, evaluate_batches, forward_batch};
use crate::model::{FormaLM, FormaLMConfig, ModelOptions, TokenInput};

pub use crate::evaluation::{
    Metrics, evaluate, evaluate_with_layout, evaluate_with_mode, synthetic_layout,
};
pub use crate::model::ForwardMode;

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub model: FormaLMConfig,
    pub task: SyntheticTask,
    pub joint_tasks: Vec<SyntheticTask>,
    pub eval_tasks: Vec<SyntheticTask>,
    pub init_checkpoint: Option<String>,

    pub forward_mode: ForwardMode,

    pub tied_output: bool,

    pub structural_rounds: Option<usize>,
    pub batch_size: usize,
    pub steps: usize,
    pub iterations: usize,

    pub learning_rate: f64,
    pub weight_decay: f32,
    pub grad_clip: f32,

    pub eval_interval: usize,
    pub eval_batches: usize,

    pub model_seed: u64,
    pub train_seed: u64,
    pub eval_seed: u64,

    pub overfit: bool,
    pub structured_pairs: bool,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            model: FormaLMConfig::default(),

            eval_tasks: vec![],
            joint_tasks: vec![],
            task: SyntheticTask::AssociativeRecall { pairs: 4 },

            init_checkpoint: None,

            forward_mode: ForwardMode::Baseline,

            tied_output: false,

            structural_rounds: None,

            batch_size: 32,
            steps: 1000,
            iterations: 2,

            learning_rate: 3e-4,
            weight_decay: 0.01,
            grad_clip: 1.0,

            eval_interval: 100,
            eval_batches: 16,

            model_seed: 123,
            train_seed: 42,
            eval_seed: 43,

            overfit: false,
            structured_pairs: false,
        }
    }
}

impl TrainingConfig {
    fn batch_forward<'a>(
        &self,
        layout: Option<&'a [InputSegment]>,
    ) -> BatchForward<'a> {
        match self.structural_rounds {
            Some(structural_rounds) => BatchForward::Ir {
                structural_rounds,
                mode: self.forward_mode,
            },

            None => BatchForward::Tokens {
                layout,
                mode: self.forward_mode,
            },
        }
    }
}

fn evaluate_suite(
    model: &FormaLM,
    validation: &[(SyntheticTask, Vec<Batch>)],
    generalized: bool,
    config: &TrainingConfig,
    device: &Device,
) -> Metrics {
    let mut total_loss = 0.0;
    let mut total_accuracy = 0.0;
    let mut total_samples = 0;

    for (task, batches) in validation {
        let layout =
            (generalized && config.structural_rounds.is_none()).then(|| synthetic_layout(*task));

        let metrics = evaluate_batches(
            model,
            batches,
            config.batch_forward(layout.as_deref()),
            config.iterations,
            device,
        );

        if generalized {
            println!(
                "  {task:?}: loss={:.6} acc={:.2}%",
                metrics.loss,
                metrics.accuracy * 100.0,
            );
        }

        total_loss += metrics.loss * metrics.samples as f64;

        total_accuracy += metrics.accuracy * metrics.samples as f64;

        total_samples += metrics.samples;
    }

    Metrics {
        loss: total_loss / total_samples as f64,
        accuracy: total_accuracy / total_samples as f64,
        samples: total_samples,
    }
}

pub fn train(config: &TrainingConfig, device: &Device) -> FormaLM {
    assert!(config.steps > 0);
    assert!(config.batch_size > 0);
    assert!(config.eval_interval > 0);
    assert!(config.eval_batches > 0);

    let generalized = !config.joint_tasks.is_empty();

    let ir_enabled = config.structural_rounds.is_some();

    if ir_enabled {
        assert!(generalized, "IR training currently requires joint tasks",);

        assert_eq!(
            config.forward_mode,
            ForwardMode::Recurrent,
            "IR currently requires recurrent forwarding",
        );

        assert!(
            config.init_checkpoint.is_none(),
            "Initial IR experiments must train from scratch",
        );
    }

    assert!(
        config.forward_mode != ForwardMode::Recurrent || generalized,
        "Recurrent mode requires generalized input",
    );

    let tasks = if generalized {
        config.joint_tasks.as_slice()
    } else {
        std::slice::from_ref(&config.task)
    };

    let eval_tasks = if config.eval_tasks.is_empty() {
        tasks
    } else {
        config.eval_tasks.as_slice()
    };

    assert!(
        generalized || config.eval_tasks.is_empty(),
        "Custom evaluation tasks require generalized input",
    );

    assert!(
        eval_tasks
            .iter()
            .all(|task| { task.seq_len() <= config.model.max_seq_len })
    );

    assert!(
        tasks
            .iter()
            .all(|task| { task.seq_len() <= config.model.max_seq_len })
    );

    assert!(!(generalized && config.structured_pairs));
    assert!(!(generalized && config.overfit));

    let device = device.clone().autodiff();
    device.seed(config.model_seed);

    let token_input = if ir_enabled {
        TokenInput::Flat
    } else if generalized {
        TokenInput::Layout
    } else if config.structured_pairs {
        match config.task {
            SyntheticTask::AssociativeRecall { .. } => TokenInput::LegacyRecall,
            SyntheticTask::PointerChasing { .. } => TokenInput::LegacyChase,
            SyntheticTask::LogicExpression { .. } => {
                panic!("LogicExpression requires generalized input");
            }
        }
    } else {
        TokenInput::Flat
    };
    let mut model = config.model.init(
        ModelOptions {
            token_input,
            tied_output: config.tied_output,
            structural_encoder: ir_enabled,
        },
        &device,
    );

    if let Some(path) = &config.init_checkpoint {
        model = model
            .try_load_file(path)
            .unwrap_or_else(|error| panic!("Failed to load initial checkpoint {path}: {error}"))
            .train();

        println!("Loaded initial checkpoint: {path}");
    }

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(config.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(config.grad_clip)))
        .init();

    let criterion = CrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&device);

    let mut train_rng = StdRng::seed_from_u64(config.train_seed);
    let mut eval_rng = StdRng::seed_from_u64(config.eval_seed);

    // Fixed validation dataset.
    let validation: Vec<_> = eval_tasks
        .iter()
        .copied()
        .map(|task| {
            (
                task,
                task.batches(config.eval_batches, config.batch_size, &mut eval_rng),
            )
        })
        .collect();

    // In overfit mode, repeatedly train on a single batch.
    let fixed_batch = config
        .overfit
        .then(|| config.task.batch(config.batch_size, &mut train_rng));

    println!("Parameters: {}", model.num_params());
    println!("Task: {:?}", config.task);
    println!("Iterations: {}", config.iterations);
    println!("Overfit: {}", config.overfit);

    let initial = evaluate_suite(&model, &validation, generalized, config, &device);

    println!(
        "step=0 val_loss={:.6} val_acc={:.2}%",
        initial.loss,
        initial.accuracy * 100.0,
    );

    let started = Instant::now();
    let mut interval_started = Instant::now();

    let mut loss_sum = 0.0f64;
    let mut interval_steps = 0usize;

    for step in 1..=config.steps {
        let task = tasks[(step - 1) % tasks.len()];

        let batch = match &fixed_batch {
            Some(batch) => batch.clone(),
            None => task.batch(config.batch_size, &mut train_rng),
        };

        let layout = (generalized && !ir_enabled).then(|| synthetic_layout(task));

        let (logits, targets) = forward_batch(
            &model,
            batch,
            config.batch_forward(layout.as_deref()),
            config.iterations,
            &device,
        );

        // 3. Loss.
        let loss = criterion.forward(logits, targets);
        let loss_value: f32 = loss.clone().into_scalar();

        assert!(
            loss_value.is_finite(),
            "Non-finite training loss at step {step}"
        );

        // 4. Backward.
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);

        // 5. Parameter update.
        model = optimizer.step(config.learning_rate, model, grads);

        loss_sum += loss_value as f64;
        interval_steps += 1;

        // 6. Evaluation.
        if step % config.eval_interval == 0 || step == config.steps {
            device.sync().expect("Device synchronization failed");

            let elapsed = interval_started.elapsed().as_secs_f64();

            let train_loss = loss_sum / interval_steps as f64;

            let samples_per_sec = (interval_steps * config.batch_size) as f64 / elapsed;

            let metrics = evaluate_suite(&model, &validation, generalized, config, &device);

            println!(
                "step={step:>6} train_loss={train_loss:.6} \
                 val_loss={:.6} val_acc={:.2}% \
                 samples/s={samples_per_sec:.1}",
                metrics.loss,
                metrics.accuracy * 100.0,
            );

            if let Some(batch) = &fixed_batch {
                let metrics = evaluate(
                    &model,
                    std::slice::from_ref(batch),
                    config.iterations,
                    &device,
                );

                println!(
                    "             overfit_loss={:.6} \
                     overfit_acc={:.2}%",
                    metrics.loss,
                    metrics.accuracy * 100.0,
                );
            }

            loss_sum = 0.0;
            interval_steps = 0;
            interval_started = Instant::now();
        }
    }

    device.sync().expect("Device synchronization failed");

    println!(
        "Training completed in {:.2}s",
        started.elapsed().as_secs_f64(),
    );

    model
}
