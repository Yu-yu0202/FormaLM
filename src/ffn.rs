use burn::module::Module;
use burn::nn::{Linear, LinearConfig, SwiGlu, SwiGluConfig};
use burn::tensor::{Device, Tensor};

#[derive(Module, Debug)]
pub struct SwiGluFfn {
    swiglu: SwiGlu,
    down: Linear,
}

impl SwiGluFfn {
    pub fn new(
        hidden_dim: usize,
        intermediate_dim: usize,
        device: &Device,
    ) -> Self {
        assert!(hidden_dim > 0 && intermediate_dim > 0);

        Self {
            swiglu: SwiGluConfig::new(hidden_dim, intermediate_dim)
                .with_bias(false)
                .init(device),
            down: LinearConfig::new(intermediate_dim, hidden_dim)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward<const D: usize>(
        &self,
        input: Tensor<D>,
    ) -> Tensor<D> {
        self.down.forward(self.swiglu.forward(input))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{Initializer, RmsNormConfig};

    fn assert_close<const D: usize>(
        tensor: Tensor<D>,
        expected: &[f32],
    ) {
        let data = tensor.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert_eq!(values.len(), expected.len());

        for (&actual, &expected) in values.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "Expected {expected}, got {actual}"
            );
        }
    }

    fn assert_valid_gradient<const D: usize>(grad: Tensor<D>) {
        let data = grad.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|v| *v != 0.0));
    }

    fn check_rms_norm(device: Device) {
        let device = device.autodiff();

        let norm = RmsNormConfig::new(2)
            .with_epsilon(1e-5)
            .init(&device);

        let input = Tensor::<2>::from_floats(
            [[1.0, 2.0], [0.0, 0.0]],
            &device,
        )
            .reshape([1, 2, 2])
            .require_grad();

        let output = norm.forward(input.clone());

        assert_eq!(output.dims(), [1, 2, 2]);

        assert_close(
            output.clone(),
            &[0.63245427, 1.2649086, 0.0, 0.0],
        );

        let grads = output.sum().backward();

        assert_valid_gradient(
            norm.gamma.grad(&grads).unwrap(),
        );

        assert_valid_gradient(
            input.grad(&grads).unwrap(),
        );
    }

    fn check_swiglu_ffn(device: Device) {
        let device = device.autodiff();

        // Use deterministic weights for numerical testing.
        let model = SwiGluFfn {
            swiglu: SwiGluConfig::new(2, 3)
                .with_bias(false)
                .with_initializer(Initializer::Ones)
                .init(&device),
            down: LinearConfig::new(3, 2)
                .with_bias(false)
                .with_initializer(Initializer::Ones)
                .init(&device),
        };

        let input = Tensor::<2>::from_floats(
            [[1.0, 0.0], [1.0, 1.0]],
            &device,
        )
            .reshape([1, 2, 2])
            .require_grad();

        let output = model.forward(input.clone());

        assert_eq!(output.dims(), [1, 2, 2]);

        assert_close(
            output.clone(),
            &[2.1931757, 2.1931757, 10.569565, 10.569565],
        );

        let grads = output.square().mean().backward();

        for projection in [
            &model.swiglu.linear_inner,
            &model.swiglu.linear_outer,
            &model.down,
        ] {
            assert_valid_gradient(
                projection.weight.grad(&grads).unwrap(),
            );
        }

        assert_valid_gradient(
            input.grad(&grads).unwrap(),
        );
    }

    #[test]
    fn rms_norm_cpu() {
        check_rms_norm(Device::flex());
    }

    #[test]
    fn rms_norm_cuda() {
        check_rms_norm(Device::cuda(0));
    }

    #[test]
    fn swiglu_ffn_cpu() {
        check_swiglu_ffn(Device::flex());
    }

    #[test]
    fn swiglu_ffn_cuda() {
        check_swiglu_ffn(Device::cuda(0));
    }
}
