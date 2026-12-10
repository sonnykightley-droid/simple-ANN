pub struct Node {
    size: usize,
    weights: Vec<f64>,
    bias: f64,
}

impl Node {
    pub fn new(size: usize) -> Node {
        Node {
            size,
            weights: vec![0f64; size],
            bias: 0f64,
        }
    }

    pub fn eval<F>(&self, prev: &[f64], mut activation: F) -> Result<f64, NodeError>
    where
        F: FnMut(f64) -> f64,
    {
        self.check_shape(prev.len())?;

        let weighted_sum: f64 = prev
            .iter()
            .zip(self.weights.iter())
            .map(|(&x, &w)| x * w)
            .sum();

        Ok(activation(weighted_sum + self.bias))
    }

    pub fn set_weights(&mut self, weights: Vec<f64>) -> Result<(), NodeError> {
        self.check_shape(weights.len())?;
        self.weights = weights;
        Ok(())
    }

    pub fn set_bias(&mut self, bias: f64) {
        self.bias = bias;
    }

    fn check_shape(&self, len: usize) -> Result<(), NodeError> {
        match self.size == len {
            true => Ok(()),
            false => Err(NodeError::WrongShape {
                input_shape: len,
                node_shape: self.size,
            }),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("Input shape ({input_shape}) does not match node shape ({node_shape})")]
    WrongShape {
        input_shape: usize,
        node_shape: usize,
    },
}

#[cfg(test)]
mod test {
    use super::*;

    mod new {
        use super::*;

        #[test]
        fn assigns_size_correctly() {
            let node = Node::new(5);

            assert_eq!(node.size, 5);
        }

        #[test]
        fn creates_correct_length_vec() {
            let node = Node::new(5);

            assert_eq!(node.weights.len(), 5);
        }

        #[test]
        fn allocates_correct_length_vec() {
            let node = Node::new(5);

            assert_eq!(node.weights.capacity(), 5);
        }

        #[test]
        fn creates_all_zeros() {
            let node = Node::new(5);

            assert!(node.weights.iter().all(|v| *v == 0f64));
            assert_eq!(node.bias, 0f64);
        }
    }

    mod set_weights {
        use super::*;

        #[test]
        fn changes_weights_to_specified_is_correct_shape() {
            let mut node = Node::new(5);

            node.set_weights(vec![1f64; 5]).unwrap();

            assert!(node.weights.iter().all(|w| *w == 1f64));
        }

        #[test]
        fn fails_for_wrong_shape() {
            let mut node = Node::new(5);

            let res = node.set_weights(vec![1f64]);

            assert!(res.is_err());
        }
    }

    #[test]
    fn set_bias() {
        let mut node = Node::new(5);

        node.set_bias(1f64);

        assert_eq!(node.bias, 1f64);
    }
}
