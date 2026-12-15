use std::fmt::Debug;

use xor_ml::{
    ann::{
        evolve::{EvolutionConfigs, evolve},
        loss::square_loss,
        network::Network,
    },
    xor::generate_batches,
};

fn main() -> anyhow::Result<()> {
    let network = Network::random(vec![2, 2, 1], sigmoid);
    let config = EvolutionConfigs {
        generation_count: 1000,
        generation_size: 100,
        batch_count: 10,
        batch_size: 5,
        random_noise_std: 0.5,
        activation: sigmoid,
        training_generator: generate_batches,
        loss_function: square_loss,
    };

    let trained = evolve(network, config)?;

    let (training, label) = generate_batches(1, 1);
    let eval = trained.forward_eval(training[0].clone())?;
    let loss = square_loss(label[0].clone(), eval)?;
    println!("{loss}");

    Ok(())
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 - f64::exp(-x))
}

fn _print_labelled_value<T: Debug>(mat: T, label: &str) {
    println!("->> {label}");
    println!("{:?}", mat);
}
