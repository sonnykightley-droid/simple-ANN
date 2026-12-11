use std::ops::{Add, AddAssign, Mul, Sub};

pub struct Matrix<T: Copy + PartialEq + Add + Mul + Sub + AddAssign> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    #[error("Invalid matrix shape")]
    WrongShape,
}

impl<T: Copy + PartialEq + Add + Mul + Sub + std::ops::AddAssign<T>> Matrix<T> {
    pub fn new(mut v: Vec<Vec<T>>) -> Result<Matrix<T>, MatrixError> {
        let rows = v.len();
        let cols = v[0].len();
        let mut data = vec![];

        for row in v.iter_mut() {
            if row.len() != cols {
                return Err(MatrixError::WrongShape);
            }

            while !row.is_empty() {
                data.push(row.remove(0));
            }
        }

        Ok(Matrix { data, rows, cols })
    }

    pub fn transpose(&self) -> Self {
        let rows = self.rows;
        let cols = self.cols;
        let mut transposed = Vec::with_capacity(self.data.len());

        for new_r in 0..rows {
            for new_c in 0..cols {
                let src_idx = new_c * self.cols + new_r;
                transposed.push(self.data[src_idx]);
            }
        }

        Self {
            data: transposed,
            rows,
            cols,
        }
    }

    pub fn element(&self, i: usize, j: usize) -> T {
        self.data[j * self.cols + i]
    }

    fn check_mult_shape(&self, other: &Matrix<T>) -> Result<(), MatrixError> {
        match self.rows == other.cols && self.cols == other.rows {
            true => Ok(()),
            false => Err(MatrixError::WrongShape),
        }
    }
}

impl<T> Add for Matrix<T>
where
    T: Copy + PartialEq + Add<Output = T> + Mul + Sub + AddAssign,
{
    type Output = Result<Matrix<T>, MatrixError>;

    fn add(self, rhs: Self) -> Self::Output {
        if (self.rows, self.cols) != (rhs.rows, rhs.cols) {
            return Err(MatrixError::WrongShape);
        }

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&l, &r)| l + r)
            .collect();

        Ok(Matrix {
            data,
            rows: self.rows,
            cols: self.cols,
        })
    }
}

impl<T> Mul for Matrix<T>
where
    T: Copy + PartialEq + Mul<Output = T> + Add + Sub + AddAssign,
{
    type Output = Result<Matrix<T>, MatrixError>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.check_mult_shape(&rhs)?;

        let mut data = Vec::with_capacity(self.data.len());

        for r in 0..self.rows {
            for c in 0..self.cols {
                data.push(self.element(c, r) * rhs.element(r, c));
            }
        }

        Ok(Self {
            data,
            rows: self.cols,
            cols: rhs.rows,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    mod new {
        use super::*;

        #[test]
        fn creates_a_new_matrix() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

            assert_eq!(m.data, vec![0, 1, 2, 3]);
        }

        #[test]
        fn fails_if_matrix_not_valid_shape() {
            let res = Matrix::new(vec![vec![0], vec![1, 2]]);

            assert!(res.is_err());
        }
    }

    mod add {
        use super::*;

        #[test]
        fn adds_two_matrices_of_same_shape() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![4, 5], vec![6, 7]]).unwrap();

            let tot = (m1 + m2).unwrap();

            assert_eq!(tot.data, vec![4, 6, 8, 10]);
            assert_eq!(tot.rows, 2);
            assert_eq!(tot.cols, 2);
        }

        #[test]
        fn rejects_two_matrices_with_different_shape() {
            let m1 = Matrix::new(vec![vec![0], vec![1]]).unwrap();
            let m2 = Matrix::new(vec![vec![0]]).unwrap();

            let res = m1 + m2;

            assert!(res.is_err());
        }
    }

    mod mul {
        use super::*;

        #[test]
        fn multiplies_two_square_matrices() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![4, 5], vec![6, 7]]).unwrap();

            let prod = (m1 * m2).unwrap();

            assert_eq!(prod.data, vec![6, 7, 26, 31]);
        }
    }
}
