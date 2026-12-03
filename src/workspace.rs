use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::tensor::{Device, Tensor};

#[derive(Module, Debug)]
pub struct LatentWorkspace {
    initial: Param<Tensor<2>>,
}

impl LatentWorkspace {
    pub fn new(
        num_slots: usize,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        assert!(num_slots > 0 && hidden_dim > 0);

        Self {
            initial: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
                .init([num_slots, hidden_dim], device),
        }
    }

    pub fn initialize(&self, batch_size: usize) -> Tensor<3> {
        assert!(batch_size > 0);

        let initial = self.initial.val();
        let [slots, hidden] = initial.dims();

        initial
            .reshape([1, slots, hidden])
            .repeat_dim(0, batch_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{GradientsParams, SgdConfig};

    fn check_workspace(device: Device) {
        let device = device.autodiff();

        let workspace = LatentWorkspace::new(4, 8, &device);

        let initial = workspace.initial.val().to_data();
        let expected = initial.as_slice::<f32>().unwrap();

        assert_eq!(expected.len(), 32);
        assert!(expected.iter().all(|v| v.is_finite()));
        assert_ne!(&expected[0..8], &expected[8..16]);

        // Batch expansion
        let state = workspace.initialize(3);

        assert_eq!(state.dims(), [3, 4, 8]);
        assert_eq!(workspace.initialize(1).dims(), [1, 4, 8]);

        let data = state.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert_eq!(values.len(), 96);

        for sample in values.as_chunks::<32>().0 {
            assert_eq!(sample, expected);
        }

        // Backward
        let loss = state.sum();
        let grads = loss.backward();

        let grad = workspace.initial.grad(&grads).unwrap();

        assert_eq!(grad.dims(), [4, 8]);

        let data = grad.to_data();
        let values = data.as_slice::<f32>().unwrap();

        for &value in values {
            assert!((value - 3.0).abs() < 1e-5);
        }

        // Optimizer
        let grads = GradientsParams::from_grads(
            grads,
            &workspace,
        );

        let mut optimizer = SgdConfig::new().init();
        let workspace = optimizer.step(0.1, workspace, grads);

        let updated = workspace.initial.val().to_data();
        let values = updated.as_slice::<f32>().unwrap();

        for (&actual, &before) in values.iter().zip(expected) {
            assert!((actual - (before - 0.3)).abs() < 1e-5);
        }
    }

    #[test]
    fn workspace_cpu() {
        check_workspace(Device::flex());
    }

    #[test]
    fn workspace_cuda() {
        check_workspace(Device::cuda(0));
    }
}
