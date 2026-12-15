use std::{
    fmt::{Debug, Display},
    iter::Sum,
    ops::{Add, AddAssign, Mul, Sub},
};

use num_traits::{One, Zero};
use rand::{
    RngExt,
    distr::uniform::{SampleRange, SampleUniform},
};

#[derive(Clone)]
pub struct Matrix<T: Copy> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T: Copy + Display> Debug for Matrix<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = String::new();

        for r in 0..self.rows {
            for c in 0..self.cols {
                out.push_str(format!("{} ", self.data[r * self.cols + c]).as_str());
            }
            out.push('\n');
        }

        write!(f, "{}", out)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    #[error("Invalid matrix shape")]
    WrongShape,
}

impl<T: Copy> Matrix<T> {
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

    pub fn random<R>(rows: usize, cols: usize, range: R) -> Matrix<T>
    where
        T: SampleUniform,
        R: SampleRange<T> + Clone,
    {
        let len = rows * cols;
        let mut rng = rand::rng();
        let mut data = Vec::with_capacity(len);

        for _ in 0..len {
            data.push(rng.random_range(range.clone()));
        }

        Self { data, rows, cols }
    }

    pub fn eye(size: usize) -> Matrix<T>
    where
        T: Zero + One,
    {
        let mut data: Vec<T> = Vec::with_capacity(size * size);

        for r in 0..size {
            for c in 0..size {
                match r == c {
                    true => data.push(T::one()),
                    false => data.push(T::zero()),
                }
            }
        }

        Matrix {
            data,
            rows: size,
            cols: size,
        }
    }

    pub fn transpose(&self) -> Self {
        let rows = self.cols;
        let cols = self.rows;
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

    pub fn element(&self, row: usize, col: usize) -> Result<T, MatrixError> {
        if row >= self.rows || col >= self.cols {
            return Err(MatrixError::WrongShape);
        }

        Ok(self.data[row * self.cols + col])
    }

    pub fn element_wise(&mut self, function: fn(T) -> T) {
        for v in self.data.iter_mut() {
            *v = function(*v);
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn sum(&self) -> T
    where
        T: Sum,
    {
        self.data.iter().copied().sum()
    }

    fn check_mult_shape(&self, other: &Matrix<T>) -> Result<(), MatrixError> {
        match self.cols == other.rows {
            true => Ok(()),
            false => Err(MatrixError::WrongShape),
        }
    }

    fn check_add_shape(&self, other: &Matrix<T>) -> Result<(), MatrixError> {
        match self.rows == other.rows && self.cols == other.cols {
            true => Ok(()),
            false => Err(MatrixError::WrongShape),
        }
    }
}

impl<T: Copy + PartialEq> PartialEq for Matrix<T> {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data && self.rows == other.rows && self.cols == other.cols
    }
}

impl<T> Add for Matrix<T>
where
    T: Copy + PartialEq + Add<Output = T>,
{
    type Output = Result<Matrix<T>, MatrixError>;

    fn add(self, rhs: Self) -> Self::Output {
        self.check_add_shape(&rhs)?;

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

impl<T> Sub for Matrix<T>
where
    T: Copy + Sub<Output = T>,
{
    type Output = Result<Matrix<T>, MatrixError>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.check_add_shape(&rhs)?;

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&l, &r)| l - r)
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
    T: Copy + Zero + Mul<Output = T> + AddAssign,
{
    type Output = Result<Matrix<T>, MatrixError>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.check_mult_shape(&rhs)?;

        let mut data: Vec<T> = Vec::with_capacity(self.rows * rhs.cols);

        for i in 0..self.rows {
            for j in 0..rhs.cols {
                let mut sum = T::zero();
                for k in 0..self.cols {
                    sum += self.element(i, k)? * rhs.element(k, j)?;
                }

                data.push(sum);
            }
        }

        Ok(Matrix {
            rows: self.rows,
            cols: rhs.cols,
            data,
        })
    }
}

impl<T: Copy + Mul<T, Output = T>> Mul<T> for Matrix<T> {
    type Output = Matrix<T>;

    fn mul(self, rhs: T) -> Self::Output {
        let data = self.data.iter().map(|v| *v * rhs).collect::<Vec<T>>();

        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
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

    #[test]
    fn random_uniform_gives_random_matrix_of_expected_size() {
        let m1 = Matrix::<f64>::random(2, 2, 0f64..1f64);
        let m2 = Matrix::<f64>::random(2, 2, 0f64..1f64);

        assert_eq!(m1.rows, 2);
        assert_eq!(m1.cols, 2);
        assert_eq!(m1.data.len(), 4);
        assert_ne!(m1, m2);
    }

    mod transpose {
        use super::*;

        #[test]
        fn identity_unchanged() {
            let m = Matrix::new(vec![vec![1, 0], vec![0, 1]]).unwrap();
            let t = m.transpose();

            assert_eq!(m, t);
        }

        #[test]
        fn square_matrix_transposed() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let t = Matrix::new(vec![vec![0, 2], vec![1, 3]]).unwrap();

            assert_eq!(m.transpose(), t);
        }

        #[test]
        fn dimensions_swapped() {
            let m = Matrix::new(vec![vec![0, 1, 2], vec![3, 4, 5]]).unwrap();
            let t = Matrix::new(vec![vec![0, 3], vec![1, 4], vec![2, 5]]).unwrap();

            assert_eq!(m.transpose(), t);
        }
    }

    mod element {
        use super::*;

        #[test]
        fn returns_element_in_matrix() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

            assert_eq!(m.element(0, 1).unwrap(), 1);
        }

        #[test]
        fn errors_for_row_too_big() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

            assert!(m.element(2, 0).is_err());
        }

        #[test]
        fn errors_for_col_too_big() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

            assert!(m.element(0, 2).is_err());
        }
    }

    mod eq {
        use super::*;

        #[test]
        fn same_data_same_shape_true() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

            assert!(m1 == m2);
        }

        #[test]
        fn same_data_different_shape_false() {
            let m1 = Matrix::new(vec![vec![0, 1, 2], vec![3, 4, 5]]).unwrap();
            let m2 = Matrix::new(vec![vec![0, 1], vec![2, 3], vec![4, 5]]).unwrap();

            assert!(m1 != m2);
        }

        #[test]
        fn different_data_same_shape_false() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![1, 2], vec![3, 4]]).unwrap();

            assert!(m1 != m2);
        }

        #[test]
        fn different_data_different_shape_false() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![1, 2, 3], vec![4, 5, 6]]).unwrap();

            assert!(m1 != m2);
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

    mod sub {
        use super::*;

        #[test]
        fn subtracts_two_matrices_of_same_shape() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![4, 5], vec![6, 7]]).unwrap();

            let diff = (m2 - m1).unwrap();
            let expected = Matrix::new(vec![vec![4, 4], vec![4, 4]]).unwrap();

            assert_eq!(diff, expected);
        }

        #[test]
        fn errors_for_mismatched_shape() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![0, 1], vec![2, 3], vec![4, 5]]).unwrap();

            let res = m1 - m2;

            assert!(res.is_err());
        }
    }

    mod mul {
        use super::*;

        #[test]
        fn multiply_by_identity_unchanged() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let i = Matrix::new(vec![vec![1, 0], vec![0, 1]]).unwrap();

            let res = i * m.clone();

            assert_eq!(res.unwrap(), m);
        }

        #[test]
        fn multiplies_square_matrices() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![4, 5], vec![6, 7]]).unwrap();

            let res = (m1 * m2).unwrap();
            let expected = Matrix::new(vec![vec![6, 7], vec![26, 31]]).unwrap();

            assert_eq!(res, expected);
        }

        #[test]
        fn wrong_shape_rejected() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m2 = Matrix::new(vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]]).unwrap();

            let res = m1 * m2;

            assert!(res.is_err());
        }

        #[test]
        fn gives_correct_shape() {
            let m1 = Matrix::new(vec![vec![0, 1], vec![2, 3], vec![4, 5]]).unwrap();
            let m2 = Matrix::new(vec![vec![0, 1, 2], vec![3, 4, 5]]).unwrap();

            let res = (m2 * m1).unwrap();

            assert_eq!(res.rows, 2);
            assert_eq!(res.cols, 2);
        }

        #[test]
        fn multiplies_by_scalar() {
            let m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();
            let m = m * 4;
            let expected = Matrix::new(vec![vec![0, 4], vec![8, 12]]).unwrap();

            assert_eq!(m, expected);
        }

        #[test]
        fn scales_a_vector() {
            let v = Matrix::new(vec![vec![0], vec![1]]).unwrap();
            let m = Matrix::new(vec![vec![2, 0], vec![0, 2]]).unwrap();

            let res = m * v;
            let expected = Matrix::new(vec![vec![0], vec![2]]).unwrap();

            assert_eq!(res.unwrap(), expected);
        }
    }

    #[test]
    fn element_wise_applies_function_to_every_element_in_place() {
        let mut m = Matrix::new(vec![vec![0, 1], vec![2, 3]]).unwrap();

        m.element_wise(|x: i32| x.pow(2));
        let expected = Matrix::new(vec![vec![0, 1], vec![4, 9]]).unwrap();

        assert_eq!(m, expected);
    }

    #[test]
    fn eye_produces_identity() {
        let e = Matrix::eye(3);
        let expected = Matrix::new(vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]]).unwrap();

        assert_eq!(e, expected);
    }
}
