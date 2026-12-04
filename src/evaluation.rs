//! Evaluation of token batches, shared by training and the research probes.

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::dataset::synthetic::{Batch, SyntheticTask};
use crate::encoder::InputSegment;
use crate::model::{FormaLM, ForwardMode};

pub(crate) fn batch_to_tensors(batch: Batch, device: &Device) -> (Tensor<2, Int>, Tensor<1, Int>) {
    let Batch {
        tokens,
        targets,
        batch_size,
        seq_len,
    } = batch;
    (
        Tensor::from_data(TensorData::new(tokens, [batch_size, seq_len]), device),
        Tensor::from_data(TensorData::new(targets, [batch_size]), device),
    )
}

#[derive(Debug, Clone, Copy)]
pub struct Metrics {
    pub loss: f64,
    pub accuracy: f64,
    pub samples: usize,
}

pub fn synthetic_layout(task: SyntheticTask) -> Vec<InputSegment> {
    use InputSegment::{Ordered, UnorderedPairs};

    match task {
        SyntheticTask::AssociativeRecall { pairs } => {
            vec![Ordered(1), UnorderedPairs(pairs), Ordered(2)]
        }
        SyntheticTask::PointerChasing { nodes, .. } => {
            vec![Ordered(1), UnorderedPairs(nodes), Ordered(3)]
        }
        SyntheticTask::LogicExpression { .. } => vec![Ordered(task.seq_len())],
    }
}

pub fn evaluate(model: &FormaLM, batches: &[Batch], iterations: usize, device: &Device) -> Metrics {
    evaluate_with_layout(model, batches, None, iterations, device)
}

pub fn evaluate_with_layout(
    model: &FormaLM,
    batches: &[Batch],
    layout: Option<&[InputSegment]>,
    iterations: usize,
    device: &Device,
) -> Metrics {
    evaluate_with_mode(
        model,
        batches,
        layout,
        iterations,
        device,
        ForwardMode::Baseline,
    )
}

pub fn evaluate_with_mode(
    model: &FormaLM,
    batches: &[Batch],
    layout: Option<&[InputSegment]>,
    iterations: usize,
    device: &Device,
    mode: ForwardMode,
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
        // TensorData takes ownership; the validation batches are kept for reuse.
        let (tokens, targets) = batch_to_tensors(batch.clone(), &device);
        let logits = mode.forward(&model, tokens, layout, iterations);
        let loss: f32 = criterion
            .forward(logits.clone(), targets.clone())
            .into_scalar();
        assert!(loss.is_finite(), "Non-finite evaluation loss");

        let predictions = logits.argmax(1).reshape([batch_size]);
        let correct: i64 = predictions.equal(targets).int().sum().into_scalar();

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
