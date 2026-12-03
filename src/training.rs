use std::time::Instant;

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{
    AdamWConfig,
    GradientsParams,
    grad_clipping::GradientClippingConfig,
};
use burn::tensor::{Device, Int, Tensor, TensorData};

use rand::{SeedableRng, rngs::StdRng};

use crate::dataset::synthetic::{Batch, SyntheticTask};
use crate::model::{FormaLM, FormaLMConfig};
use crate::encoder::InputSegment;

fn batch_to_tensors(
    batch: Batch,
    device: &Device,
) -> (Tensor<2, Int>, Tensor<1, Int>) {
    let Batch {
        tokens,
        targets,
        batch_size,
        seq_len,
    } = batch;

    let tokens = Tensor::from_data(
        TensorData::new(tokens, [batch_size, seq_len]),
        device,
    );

    let targets = Tensor::from_data(
        TensorData::new(targets, [batch_size]),
        device,
    );

    (tokens, targets)
}

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub model: FormaLMConfig,
    pub task: SyntheticTask,
    pub joint_tasks: Vec<SyntheticTask>,
    pub init_checkpoint: Option<String>,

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

            joint_tasks: vec![],
            task: SyntheticTask::AssociativeRecall {
                pairs: 4,
            },

            init_checkpoint: None,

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

#[derive(Debug, Clone, Copy)]
pub struct Metrics {
    pub loss: f64,
    pub accuracy: f64,
    pub samples: usize,
}

pub fn synthetic_layout(
    task: SyntheticTask,
) -> [InputSegment; 3] {
    use InputSegment::{Ordered, UnorderedPairs};

    match task {
        SyntheticTask::AssociativeRecall { pairs } => [
            Ordered(1),
            UnorderedPairs(pairs),
            Ordered(2),
        ],

        SyntheticTask::PointerChasing { nodes, .. } => [
            Ordered(1),
            UnorderedPairs(nodes),
            Ordered(3),
        ],
    }
}

pub fn evaluate(
    model: &FormaLM,
    batches: &[Batch],
    iterations: usize,
    device: &Device,
) -> Metrics {
    evaluate_with_layout(
        model,
        batches,
        None,
        iterations,
        device,
    )
}

pub fn evaluate_with_layout(
    model: &FormaLM,
    batches: &[Batch],
    layout: Option<&[InputSegment]>,
    iterations: usize,
    device: &Device,
) -> Metrics {
    assert!(!batches.is_empty());

    let device = device.clone().without_autodiff();
    let model = model.valid();

    let criterion = CrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&device);

    let mut total_loss = 0.0;
    let mut total_correct = 0usize;
    let mut total_samples = 0usize;

    for batch in batches {
        let batch_size = batch.batch_size;

        let (tokens, targets) =
            batch_to_tensors(batch.clone(), &device);

        let logits = match layout {
            Some(layout) => {
                model.forward_with_layout(tokens, layout, iterations)
            }
            None => model.forward(tokens, iterations),
        };

        let loss = criterion.forward(
            logits.clone(),
            targets.clone(),
        );

        let loss: f32 = loss.into_scalar();

        assert!(loss.is_finite(), "Non-finite evaluation loss");

        let predictions = logits
            .argmax(1)
            .reshape([batch_size]);

        let correct: i64 = predictions
            .equal(targets)
            .int()
            .sum()
            .into_scalar();

        total_loss += loss as f64 * batch_size as f64;
        total_correct += correct as usize;
        total_samples += batch_size;
    }

    Metrics {
        loss: total_loss / total_samples as f64,
        accuracy: total_correct as f64 / total_samples as f64,
        samples: total_samples,
    }
}

fn evaluate_suite(
    model: &FormaLM,
    validation: &[(SyntheticTask, Vec<Batch>)],
    generalized: bool,
    iterations: usize,
    device: &Device,
) -> Metrics {
    let mut total_loss = 0.0;
    let mut total_accuracy = 0.0;
    let mut total_samples = 0;

    for (task, batches) in validation {
        let layout = generalized
            .then(|| synthetic_layout(*task));

        let metrics = evaluate_with_layout(
            model,
            batches,
            layout.as_ref().map(|layout| &layout[..]),
            iterations,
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

pub fn train(
    config: &TrainingConfig,
    device: &Device,
) -> FormaLM {
    assert!(config.steps > 0);
    assert!(config.batch_size > 0);
    assert!(config.eval_interval > 0);
    assert!(config.eval_batches > 0);
    let generalized = !config.joint_tasks.is_empty();

    let tasks = if generalized {
        config.joint_tasks.as_slice()
    } else {
        std::slice::from_ref(&config.task)
    };

    assert!(
        tasks.iter().all(|task| {
            task.seq_len() <= config.model.max_seq_len
        })
    );

    assert!(!(generalized && config.structured_pairs));
    assert!(!(generalized && config.overfit));

    let device = device.clone().autodiff();
    device.seed(config.model_seed);

    let mut model = FormaLM::new(&config.model, &device);

    if generalized {
        model = model.with_structured_input(
            &config.model,
            &device,
        );
    } else if config.structured_pairs {
        model = match config.task {
            SyntheticTask::AssociativeRecall { .. } => {
                model.with_structured_recall(
                    &config.model,
                    &device,
                )
            }
            SyntheticTask::PointerChasing { .. } => {
                model.with_structured_chase(
                    &config.model,
                    &device,
                )
            }
        };
    }

    if let Some(path) = &config.init_checkpoint {
        model = model
            .try_load_file(path)
            .expect("Failed to load initial checkpoint")
            .train();

        println!("Loaded initial checkpoint: {path}");
    }

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(config.weight_decay)
        .with_grad_clipping(Some(
            GradientClippingConfig::Norm(config.grad_clip),
        ))
        .init();

    let criterion = CrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&device);

    let mut train_rng = StdRng::seed_from_u64(config.train_seed);
    let mut eval_rng = StdRng::seed_from_u64(config.eval_seed);

    // Fixed validation dataset.
    let validation: Vec<_> = tasks
        .iter()
        .copied()
        .map(|task| {
            let batches: Vec<_> = (0..config.eval_batches)
                .map(|_| {
                    task.batch(
                        config.batch_size,
                        &mut eval_rng,
                    )
                })
                .collect();

            (task, batches)
        })
        .collect();

    // In overfit mode, repeatedly train on a single batch.
    let fixed_batch = config.overfit.then(|| {
        config.task.batch(config.batch_size, &mut train_rng)
    });

    println!("Parameters: {}", model.num_params());
    println!("Task: {:?}", config.task);
    println!("Iterations: {}", config.iterations);
    println!("Overfit: {}", config.overfit);

    let initial = evaluate_suite(
        &model,
        &validation,
        generalized,
        config.iterations,
        &device,
    );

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
            None => task.batch(
                config.batch_size,
                &mut train_rng,
            ),
        };

        let (tokens, targets) =
            batch_to_tensors(batch, &device);

        let logits = if generalized {
            let layout = synthetic_layout(task);

            model.forward_with_layout(
                tokens,
                &layout,
                config.iterations,
            )
        } else {
            model.forward(tokens, config.iterations)
        };

        // 3. Loss.
        let loss = criterion.forward(logits, targets);
        let loss_value: f32 = loss.clone().into_scalar();

        assert!(
            loss_value.is_finite(),
            "Non-finite training loss at step {step}"
        );

        // 4. Backward.
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(
            grads,
            &model,
        );

        // 5. Parameter update.
        model = optimizer.step(
            config.learning_rate,
            model,
            grads,
        );

        loss_sum += loss_value as f64;
        interval_steps += 1;

        // 6. Evaluation.
        if step % config.eval_interval == 0
            || step == config.steps
        {
            device.sync().expect("Device synchronization failed");

            let elapsed = interval_started.elapsed().as_secs_f64();

            let train_loss = loss_sum / interval_steps as f64;

            let samples_per_sec =
                (interval_steps * config.batch_size) as f64
                    / elapsed;

            let metrics = evaluate_suite(
                &model,
                &validation,
                generalized,
                config.iterations,
                &device,
            );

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
