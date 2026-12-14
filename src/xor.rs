use rand::RngExt;

use crate::matrix::Matrix;

pub fn generate(n_points: usize) -> (Vec<Matrix<f64>>, Vec<f64>) {
    let mut inp: Vec<Matrix<f64>> = Vec::with_capacity(n_points);
    let mut out: Vec<f64> = Vec::with_capacity(n_points);
    let mut rng = rand::rng();

    for _ in 0..n_points {
        let x1 = rng.random_range(0f64..1f64);
        let x2 = rng.random_range(0f64..1f64);

        inp.push(Matrix::new(vec![vec![x1, x2]]).unwrap().transpose());
        out.push(qualify(x1, x2));
    }

    (inp, out)
}

fn qualify(x1: f64, x2: f64) -> f64 {
    let right = x1 > 0.5;
    let top = x2 > 0.5;

    match right ^ top {
        true => 1f64,
        false => 0f64,
    }
}
