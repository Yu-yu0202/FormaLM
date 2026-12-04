use std::error::Error;
use std::fmt;
use std::path::Path;

use burn::module::Module;
use burn::store::ModuleRecord;
use burn::tensor::Device;
use clap::{Args, ValueEnum};
use formalm::dataset::synthetic::{Batch, SyntheticTask};
use formalm::model::{FormaLM, FormaLMConfig, ForwardMode, ModelOptions, TokenInput};
use rand::{SeedableRng, rngs::StdRng};

pub const JOINT_LOGIC_CHECKPOINT: &str = "checkpoints/joint-logic-warmstart.bpk";
pub const PROBE_SEED: u64 = 44;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    Cpu,
    Cuda,
}

impl Backend {
    pub fn device(self) -> Device {
        match self {
            Self::Cpu => Device::flex(),
            Self::Cuda => Device::cuda(0),
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_possible_value().unwrap().get_name())
    }
}

#[derive(Args)]
pub struct InferenceArgs {
    /// Backend used for inference.
    #[arg(long, value_enum, default_value_t = Backend::Cuda)]
    pub backend: Backend,
    #[command(flatten)]
    pub tying: TyingArgs,
}

#[derive(Args)]
pub struct TyingArgs {
    /// Require a checkpoint with a shared embedding and output weight.
    #[arg(long, conflicts_with = "untied")]
    tied: bool,
    /// Require a checkpoint with an independent output weight.
    #[arg(long)]
    untied: bool,
}

impl TyingArgs {
    fn required(&self) -> Option<bool> {
        match (self.tied, self.untied) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            (false, false) => None,
            (true, true) => unreachable!("Clap rejects conflicting tying flags"),
        }
    }
}

pub fn forward_mode(recurrent: bool) -> ForwardMode {
    if recurrent {
        ForwardMode::Recurrent
    } else {
        ForwardMode::Baseline
    }
}

pub fn probe_batches(task: SyntheticTask) -> Vec<Batch> {
    task.batches(32, 32, &mut StdRng::seed_from_u64(PROBE_SEED))
}

pub fn load_checkpoint(
    path: &Path,
    config: &FormaLMConfig,
    token_input: TokenInput,
    tying: &TyingArgs,
    device: &Device,
) -> Result<(FormaLM, bool), Box<dyn Error>> {
    load_checkpoint_with_structure(
        path,
        config,
        token_input,
        tying,
        device,
        false,
    )
}

pub fn load_checkpoint_with_structure(
    path: &Path,
    config: &FormaLMConfig,
    token_input: TokenInput,
    tying: &TyingArgs,
    device: &Device,
    structural_encoder: bool,
) -> Result<(FormaLM, bool), Box<dyn Error>> {
    let restore = || {
        let record = ModuleRecord::load(path)?;

        let model = config.init(
            ModelOptions {
                token_input,
                structural_encoder,
                ..Default::default()
            },
            device,
        );

        restore_record(model, record, tying.required())
    };

    restore().map_err(
        |error| format!("{}: {error}", path.display()).into(),
    )
}

fn restore_record(
    model: FormaLM,
    record: ModuleRecord,
    tied: Option<bool>,
) -> Result<(FormaLM, bool), Box<dyn Error>> {
    match tied {
        Some(true) => Ok((model.with_tied_output().try_load_record(record)?.valid(), true)),
        Some(false) => Ok((model.try_load_record(record)?.valid(), false)),
        // Burn checks both missing and unused tensors. The two models differ by
        // the output head, so exactly one can match a valid, complete record.
        None => match model.clone().try_load_record(record.clone()) {
            Ok(model) => Ok((model.valid(), false)),
            Err(untied_error) => match model.with_tied_output().try_load_record(record) {
                Ok(model) => Ok((model.valid(), true)),
                Err(tied_error) => Err(format!(
                    "checkpoint matches neither output configuration (untied: {untied_error}; tied: {tied_error})"
                ).into()),
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_tying_and_rejects_a_mismatched_override() {
        let device = Device::flex();
        let new_model = || {
            FormaLMConfig::default().init(
                ModelOptions {
                    token_input: TokenInput::Layout,
                    ..Default::default()
                },
                &device,
            )
        };

        for tied in [false, true] {
            let checkpoint_model = if tied {
                new_model().with_tied_output()
            } else {
                new_model()
            };
            let expected = checkpoint_model.num_params();
            let record =
                ModuleRecord::from_bytes(checkpoint_model.into_record().into_bytes().unwrap())
                    .unwrap();

            let (loaded, detected) = restore_record(new_model(), record.clone(), None).unwrap();
            assert_eq!(detected, tied);
            assert_eq!(loaded.num_params(), expected);
            assert!(restore_record(new_model(), record.clone(), Some(tied)).is_ok());
            assert!(restore_record(new_model(), record, Some(!tied)).is_err());
        }
    }
}
