use crate::matrix::{Matrix, MatrixError};

pub struct Layer {
    weights: Matrix<f64>,
    biases: Matrix<f64>,
    activation: fn(f64) -> f64,
}

impl Layer {
    pub fn random(size: usize, activation: fn(f64) -> f64) -> Layer {
        Layer {
            weights: Matrix::<f64>::random(size, size, 0f64..1f64),
            biases: Matrix::<f64>::random(size, 1, 0f64..1f64),
            activation,
        }
    }

    pub fn new(weights: Matrix<f64>, biases: Matrix<f64>, activation: fn(f64) -> f64) -> Layer {
        Layer {
            weights,
            biases,
            activation,
        }
    }

    pub fn eval(&self, inp: Matrix<f64>) -> Result<Matrix<f64>, MatrixError> {
        let mut z = (self.weights.clone() * inp)?;
        z = (z + self.biases.clone())?;
        z.element_wise(self.activation);
        Ok(z)
    }
}

pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    pub fn new(widths: Vec<usize>, activation: fn(f64) -> f64) -> Network {
        let mut layers: Vec<Layer> = Vec::with_capacity(widths.len());

        for width in widths.iter() {
            layers.push(Layer::random(*width, activation));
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
    use super::*;

    #[test]
    fn generates_a_randomised_layer_with_correct_size() {
        let layer = Layer::random(2, |x| x);

        assert_eq!(layer.weights.shape(), (2, 2));
        assert_eq!(layer.biases.shape(), (1, 2));
    }

    #[test]
    fn new_seeds_matrices() {
        let weights = Matrix::<f64>::random(2, 2, 0f64..1f64);
        let biases = Matrix::<f64>::random(1, 2, 0f64..1f64);
        let layer = Layer::new(weights.clone(), biases.clone(), |x| x);

        assert_eq!(layer.weights, weights);
        assert_eq!(layer.biases, biases);
    }

    mod eval {
        use super::*;

        #[test]
        fn evaluates_layer() {
            let weights = Matrix::new(vec![vec![1f64, 0f64], vec![0f64, 1f64]]).unwrap();
            let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
            let layer = Layer::new(weights, biases, |x| x);
            let inp = Matrix::new(vec![vec![1f64, 1f64]]).unwrap().transpose();

            let out = layer.eval(inp.clone()).unwrap();

            assert_eq!(out, inp);
        }

        #[test]
        fn applies_weights() {
            let weights = Matrix::new(vec![vec![0f64, 1f64], vec![2f64, 3f64]]).unwrap();
            let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
            let layer = Layer::new(weights, biases, |x| x);
            let inp = Matrix::new(vec![vec![1f64, 1f64]]).unwrap().transpose();

            let out = layer.eval(inp).unwrap();
            let expected = Matrix::new(vec![vec![1f64, 5f64]]).unwrap().transpose();

            assert_eq!(out, expected);
        }

        #[test]
        fn appplies_biases() {
            let weights = Matrix::new(vec![vec![0f64, 1f64], vec![2f64, 3f64]]).unwrap();
            let biases = Matrix::new(vec![vec![1f64, 2f64]]).unwrap().transpose();
            let layer = Layer::new(weights, biases.clone(), |x| x);
            let inp = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();

            let out = layer.eval(inp).unwrap();

            assert_eq!(out, biases);
        }

        #[test]
        fn applies_activation() {
            let weights = Matrix::<f64>::eye(2);
            let biases = Matrix::new(vec![vec![0f64, 0f64]]).unwrap().transpose();
            let layer = Layer::new(weights, biases, |x| x * x);
            let inp = Matrix::new(vec![vec![1f64, 2f64]]).unwrap().transpose();

            let out = layer.eval(inp).unwrap();
            let expected = Matrix::new(vec![vec![1f64, 4f64]]).unwrap().transpose();

            assert_eq!(out, expected);
        }
    }
}
