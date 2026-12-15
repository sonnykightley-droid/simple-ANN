use crate::matrix::matrix::Matrix;

pub fn square_loss(predicted: Matrix<f64>, actual: Matrix<f64>) -> anyhow::Result<f64> {
    let mut diff = (actual - predicted)?;
    diff.element_wise(|x| x * x);
    Ok(diff.sum())
}

#[cfg(test)]
mod test {
    use super::*;

    mod square_loss {
        use super::*;

        #[test]
        fn same_value_gives_zero() {
            let loss = square_loss(
                Matrix::new(vec![vec![0.0, 1.0]]).unwrap(),
                Matrix::new(vec![vec![0.0, 1.0]]).unwrap(),
            )
            .unwrap();

            assert_eq!(loss, 0.0);
        }

        #[test]
        fn error_direction_not_important() {
            let actual = Matrix::new(vec![vec![0.0]]).unwrap();

            let poss_diff =
                square_loss(Matrix::new(vec![vec![1.0]]).unwrap(), actual.clone()).unwrap();
            let neg_diff = square_loss(Matrix::new(vec![vec![-1.0]]).unwrap(), actual).unwrap();

            assert_eq!(poss_diff, neg_diff);
        }

        #[test]
        fn doubling_error_quadruples_loss() {
            let actual = Matrix::new(vec![vec![0.0]]).unwrap();

            let low_err = Matrix::new(vec![vec![1.0]]).unwrap();
            let high_err = Matrix::new(vec![vec![2.0]]).unwrap();

            let low_loss = square_loss(low_err, actual.clone()).unwrap();
            let high_loss = square_loss(high_err, actual).unwrap();

            assert_eq!(high_loss / low_loss, 4.0);
        }
    }
}
