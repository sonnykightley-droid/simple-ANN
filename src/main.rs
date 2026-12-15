use std::fmt::Debug;

use xor_ml::{ann::network::Network, xor::generate};

fn main() {
    let (inp, out) = generate(10);
    let network = Network::new(vec![2, 2, 1], sigmoid);

    for (input, output) in inp.iter().zip(out.iter()) {
        print_labelled_value(input, "input");

        let prediction = network.forward_eval(input.clone());
        if let Ok(pred) = prediction {
            print_labelled_value(&pred, "prediction");
        } else {
            println!("FAILED TO COMPUTE");
        }

        print_labelled_value(output, "actual");
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 - f64::exp(-x))
}

fn print_labelled_value<T: Debug>(mat: T, label: &str) {
    println!("->> {label}");
    println!("{:?}", mat);
}
