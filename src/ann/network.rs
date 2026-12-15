use crate::{ann::layer::Layer, matrix::Matrix};

pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    pub fn new(
        weights: Vec<Matrix<f64>>,
        biases: Vec<Matrix<f64>>,
        activation: fn(f64) -> f64,
    ) -> anyhow::Result<Network> {
        if weights.len() != biases.len() {
            return Err(anyhow::Error::msg("weights and biases must be same length"));
        }

        let mut layers: Vec<Layer> = Vec::with_capacity(weights.len());

        for (weight, bias) in weights.iter().zip(biases.iter()) {
            layers.push(Layer::new(weight.clone(), bias.clone(), activation));
        }

        Ok(Network { layers })
    }

    pub fn random(widths: Vec<usize>, activation: fn(f64) -> f64) -> Network {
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

    pub fn params(&self) -> (Vec<Matrix<f64>>, Vec<Matrix<f64>>) {
        let mut weights: Vec<Matrix<f64>> = Vec::with_capacity(self.layers.len());
        let mut biases: Vec<Matrix<f64>> = Vec::with_capacity(self.layers.len());

        for layer in self.layers.iter() {
            weights.push(layer.weights());
            biases.push(layer.biases());
        }

        (weights, biases)
    }

    pub fn update_params(
        &mut self,
        weights: Vec<Matrix<f64>>,
        biases: Vec<Matrix<f64>>,
    ) -> anyhow::Result<()> {
        if weights.len() != self.layers.len() || biases.len() != self.layers.len() {
            return Err(anyhow::Error::msg("parameter vectors of the wrong length"));
        }

        for ((layer, weight), bias) in self
            .layers
            .iter_mut()
            .zip(weights.iter())
            .zip(biases.iter())
        {
            layer.set_weights(weight.clone())?;
            layer.set_biases(bias.clone())?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod test {
    use crate::{ann::layer::Layer, matrix::Matrix};

    use super::*;

    #[test]
    fn builds_a_layer_per_consecutive_width_pair() {
        let net = Network::random(vec![3, 4, 2], |x| x);

        assert_eq!(net.layers.len(), 2);
        assert_eq!(net.layers[0].weights_shape(), (4, 3));
        assert_eq!(net.layers[0].biases_shape(), (4, 1));
        assert_eq!(net.layers[1].weights_shape(), (2, 4));
        assert_eq!(net.layers[1].biases_shape(), (2, 1));
    }

    #[test]
    fn forward_eval_produces_output_of_final_layer_width() {
        let net = Network::random(vec![3, 4, 2], |x| x);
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

    #[test]
    fn params_gives_the_current_parameters() {
        let weights = Matrix::<f64>::eye(2);
        let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
        let layer1 = Layer::new(weights.clone(), biases.clone(), |x| x);
        let layer2 = Layer::new(weights.clone(), biases.clone(), |x| x);
        let net = Network {
            layers: vec![layer1, layer2],
        };

        let params = net.params();

        assert_eq!(params.0, vec![weights.clone(), weights]);
        assert_eq!(params.1, vec![biases.clone(), biases]);
    }

    mod update_params {
        use std::vec;

        use super::*;

        fn init() -> (Network, Matrix<f64>, Matrix<f64>) {
            let weights = Matrix::<f64>::eye(2);
            let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
            let layer1 = Layer::new(weights.clone(), biases.clone(), |x| x);
            let layer2 = Layer::new(weights.clone(), biases.clone(), |x| x);
            let net = Network {
                layers: vec![layer1, layer2],
            };

            (net, weights, biases)
        }

        fn assert_unchaged(network: Network, weight: Matrix<f64>, bias: Matrix<f64>) {
            let (weights, biases) = network.params();
            assert!(weights.iter().all(|w| *w == weight));
            assert!(biases.iter().all(|b| *b == bias));
        }

        #[test]
        fn rejects_weights_of_wrong_length() {
            let (mut net, weight, bias) = init();
            let weights = vec![weight.clone(), weight.clone(), weight.clone()];
            let biases = vec![bias.clone(), bias.clone()];

            let res = net.update_params(weights, biases);

            assert!(res.is_err());
            assert_unchaged(net, weight, bias);
        }

        #[test]
        fn rejects_biases_of_wrong_length() {
            let (mut n, w, b) = init();
            let weights = vec![w.clone(), w.clone()];
            let biases = vec![b.clone(), b.clone(), b.clone()];

            let res = n.update_params(weights, biases);

            assert!(res.is_err());
            assert_unchaged(n, w, b);
        }

        #[test]
        fn rejects_weights_of_wrong_shape() {
            let (mut n, weight, bias) = init();
            let w = Matrix::<f64>::eye(3);
            let weights = vec![w.clone(), w.clone()];
            let biases = vec![bias.clone(), bias.clone()];

            let res = n.update_params(weights, biases);

            assert!(res.is_err());
            assert_unchaged(n, weight, bias);
        }

        #[test]
        fn rejects_biases_of_wrong_shape() {
            let (mut n, weight, bias) = init();
            let b = Matrix::<f64>::random(1, 1, 0f64..1f64);
            let weights = vec![weight.clone(), weight.clone()];
            let biases = vec![b.clone(), b.clone()];

            let res = n.update_params(weights, biases);

            assert!(res.is_err());
            assert_unchaged(n, weight, bias);
        }

        #[test]
        fn updates_parameters_when_shapes_match() {
            let (mut n, _, _) = init();
            let w = Matrix::new(vec![vec![0f64, 1f64], vec![1f64, 0f64]]).unwrap();
            let b = Matrix::new(vec![vec![10f64, 11f64]]).unwrap().transpose();
            let weights = vec![w.clone(), w.clone()];
            let biases = vec![b.clone(), b.clone()];

            let res = n.update_params(weights.clone(), biases.clone());

            assert!(res.is_ok());
            let (set_weights, set_biases) = n.params();
            assert_eq!(set_weights, weights);
            assert_eq!(set_biases, biases);
        }
    }
}
