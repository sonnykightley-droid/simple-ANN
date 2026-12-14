use crate::{ann::layer::Layer, matrix::Matrix};

pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    pub fn new(widths: Vec<usize>, activation: fn(f64) -> f64) -> Network {
        let mut layers: Vec<Layer> = Vec::with_capacity(widths.len().saturating_sub(1));

        for pair in widths.windows(2) {
            layers.push(Layer::random(pair[0], pair[1], activation));
        }

        Network { layers }
    }

    pub fn forward_eval(&self, inp: Matrix<f64>) -> anyhow::Result<Matrix<f64>> {
        let mut a = inp;
        for layer in &self.layers {
            a = layer.eval(a)?;
        }

        Ok(a)
    }
}

#[cfg(test)]
mod test {
    use crate::{ann::layer::Layer, matrix::Matrix};

    use super::*;

    #[test]
    fn builds_a_layer_per_consecutive_width_pair() {
        let net = Network::new(vec![3, 4, 2], |x| x);

        assert_eq!(net.layers.len(), 2);
        assert_eq!(net.layers[0].weights_shape(), (4, 3));
        assert_eq!(net.layers[0].biases_shape(), (4, 1));
        assert_eq!(net.layers[1].weights_shape(), (2, 4));
        assert_eq!(net.layers[1].biases_shape(), (2, 1));
    }

    #[test]
    fn forward_eval_produces_output_of_final_layer_width() {
        let net = Network::new(vec![3, 4, 2], |x| x);
        let inp = Matrix::new(vec![vec![0f64], vec![0f64], vec![0f64]]).unwrap();

        let out = net.forward_eval(inp).unwrap();

        assert_eq!(out.shape(), (2, 1));
    }

    #[test]
    fn forward_eval_chains_layers_with_identity_weights_and_activation() {
        let weights = Matrix::<f64>::eye(2);
        let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
        let layer1 = Layer::new(weights.clone(), biases.clone(), |x| x);
        let layer2 = Layer::new(weights, biases, |x| x);
        let net = Network {
            layers: vec![layer1, layer2],
        };
        let inp = Matrix::new(vec![vec![1f64, 2f64]]).unwrap().transpose();

        let out = net.forward_eval(inp.clone()).unwrap();

        assert_eq!(out, inp);
    }
}
