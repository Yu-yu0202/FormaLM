use std::path::PathBuf;

use burn::tensor::Device;
use clap::Parser;

use rand::{SeedableRng, rngs::StdRng};

use formalm::dataset::logic::{
    FALSE, LogicExpr, LogicOp, LogicSplit, TRUE, sample_expression_with_target,
};
use formalm::dataset::synthetic::{Batch, SyntheticTask};
use formalm::evaluation::{evaluate_with_mode, synthetic_layout};
use formalm::model::{FormaLM, FormaLMConfig, ForwardMode, TokenInput};

pub mod common;
use common::{InferenceArgs, JOINT_LOGIC_CHECKPOINT, PROBE_SEED, forward_mode, load_checkpoint};

#[derive(Parser)]
struct Cli {
    #[arg(default_value = JOINT_LOGIC_CHECKPOINT)]
    checkpoint: PathBuf,
    #[command(flatten)]
    inference: InferenceArgs,
    /// Re-read the input before each reasoning step.
    #[arg(long)]
    recurrent: bool,
}

fn enumerate_expressions(operands: usize) -> Vec<LogicExpr> {
    assert!(operands > 0);

    if operands == 1 {
        return vec![LogicExpr::Literal(false), LogicExpr::Literal(true)];
    }

    let mut expressions = Vec::new();

    for lhs_count in 1..operands {
        let rhs_count = operands - lhs_count;

        let left = enumerate_expressions(lhs_count);
        let right = enumerate_expressions(rhs_count);

        for lhs in &left {
            for rhs in &right {
                for op in [LogicOp::And, LogicOp::Or, LogicOp::Xor] {
                    expressions.push(LogicExpr::binary(op, lhs.clone(), rhs.clone()));
                }
            }
        }
    }

    expressions
}

fn evaluation_expressions(operands: usize, split: LogicSplit) -> Vec<LogicExpr> {
    if operands <= 5 {
        return enumerate_expressions(operands)
            .into_iter()
            .filter(|expr| split.accepts(expr))
            .collect();
    }

    let mut rng = StdRng::seed_from_u64(PROBE_SEED);
    let mut expressions = Vec::with_capacity(4096);

    for target in [false, true] {
        for _ in 0..2048 {
            expressions.push(sample_expression_with_target(
                operands, split, target, &mut rng,
            ));
        }
    }

    expressions
}

fn evaluate_logic(
    model: &FormaLM,
    task: SyntheticTask,
    expressions: &[LogicExpr],
    device: &Device,
    mode: ForwardMode,
) -> f64 {
    let layout = synthetic_layout(task);
    let seq_len = task.seq_len();

    let mut accuracy = 0.0;

    for target in [false, true] {
        let selected: Vec<_> = expressions
            .iter()
            .filter(|expr| expr.evaluate() == target)
            .collect();

        assert!(!selected.is_empty());

        let target_id = if target { TRUE } else { FALSE };

        let batches: Vec<_> = selected
            .chunks(32)
            .map(|chunk| {
                Batch::from_rows(
                    seq_len,
                    chunk.iter().map(|expr| (expr.to_tokens(), target_id)),
                )
            })
            .collect();

        let metrics = evaluate_with_mode(model, &batches, Some(&layout), 2, device, mode);

        accuracy += metrics.accuracy;
    }

    accuracy / 2.0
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

    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>12}",
        "Operands", "Train", "HeldOut", "Train N", "HeldOut N",
    );

    for operands in [2, 3, 4, 5, 6, 8, 12, 16] {
        let mut results = Vec::new();

        for split in [LogicSplit::Train, LogicSplit::HeldOut] {
            if operands == 2 && split == LogicSplit::HeldOut {
                results.push(None);
                continue;
            }

            let task = SyntheticTask::LogicExpression { operands, split };

            let expressions = evaluation_expressions(operands, split);

            let accuracy = evaluate_logic(&model, task, &expressions, &device, mode);

            results.push(Some((accuracy * 100.0, expressions.len())));
        }

        let format_accuracy = |result: Option<(f64, usize)>| match result {
            Some((acc, _)) => format!("{acc:.2}%"),
            None => "-".to_owned(),
        };

        let format_count = |result: Option<(f64, usize)>| match result {
            Some((_, count)) => count.to_string(),
            None => "-".to_owned(),
        };

        println!(
            "{operands:>8} {:>12} {:>12} {:>12} {:>12}",
            format_accuracy(results[0]),
            format_accuracy(results[1]),
            format_count(results[0]),
            format_count(results[1]),
        );
    }
    Ok(())
}
