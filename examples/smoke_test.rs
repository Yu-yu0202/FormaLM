use burn::module::Module;
use burn::nn::{Initializer, LinearConfig};
use burn::optim::{GradientsParams, SgdConfig};
use burn::tensor::{Device, Tensor};
use clap::Parser;

pub mod common;
use common::Backend;

#[derive(Parser)]
struct Cli {
    /// Run on one backend (defaults to running on both).
    #[arg(long, value_enum)]
    backend: Option<Backend>,
}

const LEARNING_RATE: f64 = 0.1;
const STEPS: usize = 50;

fn test_training(name: &str, device: Device) {
    let train_device = device.clone().autodiff();

    let mut model = LinearConfig::new(1, 1)
        .with_bias(true)
        .with_initializer(Initializer::Zeros)
        .init(&train_device);

    let mut optimizer = SgdConfig::new().init();

    let inputs = Tensor::<2>::from_data([[-2.0_f32], [-1.0], [0.0], [1.0], [2.0]], &train_device);

    let targets = Tensor::<2>::from_data([[-3.0_f32], [-1.0], [1.0], [3.0], [5.0]], &train_device);

    // Training loop
    for step in 0..STEPS {
        // Forward
        let predictions = model.forward(inputs.clone());

        // Mean squared error
        let loss = (predictions - targets.clone()).square().mean();

        if step % 10 == 0 {
            let value: f32 = loss.clone().into_scalar();
            println!("[{name}] Step {step}: loss = {value:.8}");
        }

        // Backward
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);

        // Update parameters
        model = optimizer.step(LEARNING_RATE, model, grads);
    }

    // Inference
    let model = model.valid();

    let test_input = Tensor::<2>::from_data([[3.0_f32]], &device);

    let prediction: f32 = model.forward(test_input).into_scalar();

    println!("[{name}] Prediction: {prediction}");
    println!("[{name}] Expected: 7.0");

    assert!((prediction - 7.0).abs() < 1e-3);

    println!("[{name}] Training test passed!");
}

fn main() {
    let cli = Cli::parse();
    for (backend, name) in [(Backend::Cpu, "CPU"), (Backend::Cuda, "CUDA")] {
        if cli.backend.is_none_or(|selected| selected == backend) {
            test_training(name, backend.device());
        }
    }
}
