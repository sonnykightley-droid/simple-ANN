use crate::matrix::{Matrix, MatrixError};

pub struct Layer {
    weights: Matrix<f64>,
    biases: Matrix<f64>,
    activation: fn(f64) -> f64,
}

impl Layer {
    pub fn random(inp: usize, width: usize, activation: fn(f64) -> f64) -> Layer {
        Layer {
            weights: Matrix::<f64>::random(width, inp, 0f64..1f64),
            biases: Matrix::<f64>::random(width, 1, 0f64..1f64),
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
        let batch_size = z.shape().1;
        let expanded_biases = broadcast_col_vector(&self.biases, batch_size)?;
        z = (z + expanded_biases)?;
        z.element_wise(self.activation);
        Ok(z)
    }

    pub fn weights_shape(&self) -> (usize, usize) {
        self.weights.shape()
    }

    pub fn biases_shape(&self) -> (usize, usize) {
        self.biases.shape()
    }

    pub fn weights(&self) -> Matrix<f64> {
        self.weights.clone()
    }

    pub fn biases(&self) -> Matrix<f64> {
        self.biases.clone()
    }

    pub fn set_weights(&mut self, weights: Matrix<f64>) -> anyhow::Result<()> {
        if self.weights.shape() != weights.shape() {
            return Err(MatrixError::WrongShape.into());
        }
        self.weights = weights;
        Ok(())
    }

    pub fn set_biases(&mut self, biases: Matrix<f64>) -> anyhow::Result<()> {
        if self.biases.shape() != biases.shape() {
            return Err(MatrixError::WrongShape.into());
        }
        self.biases = biases;
        Ok(())
    }
}

fn broadcast_col_vector(col: &Matrix<f64>, width: usize) -> Result<Matrix<f64>, MatrixError> {
    let (rows, cols) = col.shape();
    if cols != 1 {
        return Err(MatrixError::WrongShape);
    }

    let mut grid = Vec::with_capacity(rows);
    for r in 0..rows {
        grid.push(vec![col.element(r, 0)?; width]);
    }
    Matrix::new(grid)
}

#[cfg(test)]
mod test {
    use crate::matrix::Matrix;

    use super::*;

    #[test]
    fn generates_a_randomised_layer_with_correct_size() {
        let layer = Layer::random(3, 2, |x| x);

        assert_eq!(layer.weights.shape(), (2, 3));
        assert_eq!(layer.biases.shape(), (2, 1));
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

    #[test]
    fn weight_and_bias_getters() {
        let w = Matrix::<f64>::random(2, 2, 0f64..1f64);
        let b = Matrix::<f64>::random(2, 1, 0f64..1f64);
        let layer = Layer::new(w.clone(), b.clone(), |x| x);

        assert_eq!(layer.weights(), w);
        assert_eq!(layer.biases(), b);
    }

    mod setters {
        use super::*;

        #[test]
        fn weights_setter_rejects_new_shape() {
            let mut layer = Layer::random(2, 2, |x| x);
            let w = Matrix::<f64>::random(3, 3, 0f64..1f64);

            let res = layer.set_weights(w.clone());

            assert!(res.is_err());
            assert_ne!(layer.weights, w);
        }

        #[test]
        fn bias_setter_rejects_new_shape() {
            let mut layer = Layer::random(2, 2, |x| x);
            let b = Matrix::<f64>::random(3, 1, 0f64..1f64);

            let res = layer.set_biases(b.clone());

            assert!(res.is_err());
            assert_ne!(layer.biases, b);
        }
    }

    mod broadcast_col_vector {
        use super::*;

        #[test]
        fn broadcasts_vector_to_correct_width() {
            let v = Matrix::new(vec![vec![0f64, 1f64]]).unwrap().transpose();
            let broadcast = broadcast_col_vector(&v, 2).unwrap();
            let expected = Matrix::new(vec![vec![0f64, 0f64], vec![1f64, 1f64]]).unwrap();

            assert_eq!(broadcast, expected);
        }
    }
}
