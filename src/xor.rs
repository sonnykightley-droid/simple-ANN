use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

use crate::matrix::Matrix;

pub fn generate_with_rng<R: Rng>(n_points: usize, rng: &mut R) -> (Vec<Matrix<f64>>, Vec<f64>) {
    let mut inp: Vec<Matrix<f64>> = Vec::with_capacity(n_points);
    let mut out: Vec<f64> = Vec::with_capacity(n_points);

    for _ in 0..n_points {
        let x1 = rng.random_range(0f64..1f64);
        let x2 = rng.random_range(0f64..1f64);

        inp.push(Matrix::new(vec![vec![x1, x2]]).unwrap().transpose());
        out.push(qualify(x1, x2));
    }

    (inp, out)
}

pub fn generate(n_points: usize) -> (Vec<Matrix<f64>>, Vec<f64>) {
    let mut rng = StdRng::from_rng(&mut rand::rng());
    generate_with_rng(n_points, &mut rng)
}

fn qualify(x1: f64, x2: f64) -> f64 {
    let right = x1 > 0.5;
    let top = x2 > 0.5;

    match right ^ top {
        true => 1f64,
        false => 0f64,
    }
}

#[cfg(test)]
mod test {
    use super::*;

    mod qualify {
        use super::*;

        fn test_case(x1: f64, x2: f64, expected: f64) {
            assert_eq!(qualify(x1, x2), expected);
        }

        #[test]
        fn lower_left_quadrant() {
            test_case(0.2, 0.1, 0.0);
        }

        #[test]
        fn lower_right_quadrant() {
            test_case(0.8, 0.2, 1.0);
        }

        #[test]
        fn upper_left_quadrant() {
            test_case(0.2, 0.8, 1.0);
        }

        #[test]
        fn upper_right_quadrant() {
            test_case(0.7, 0.8, 0.0);
        }

        #[test]
        fn x1_threshold() {
            test_case(0.5, 0.2, 0.0);
            test_case(0.5, 0.8, 1.0);
        }

        #[test]
        fn x2_threshold() {
            test_case(0.2, 0.5, 0.0);
            test_case(0.8, 0.5, 1.0);
        }

        #[test]
        fn both_threshold() {
            test_case(0.5, 0.5, 0.0);
        }

        #[test]
        fn adjacent_to_threshold_f64() {
            let below_half = 0.5f64.next_down();
            let above_half = 0.5f64.next_up();

            assert!(below_half < 0.5);
            assert!(above_half > 0.5);

            test_case(below_half, 0.8, 1.0);
            test_case(above_half, 0.8, 0.0);
            test_case(0.2, below_half, 0.0);
            test_case(0.2, above_half, 1.0);
        }

        #[test]
        fn out_of_unit_range_and_neg_zero() {
            test_case(-0.0, 0.0, 0.0);
            test_case(-10.0, 10.0, 1.0);
            test_case(1.5, 2.5, 0.0);
        }

        #[test]
        fn infinities_and_nan() {
            test_case(f64::INFINITY, 0.2, 1.0);
            test_case(f64::NEG_INFINITY, 0.8, 1.0);
            test_case(f64::INFINITY, f64::INFINITY, 0.0);
            test_case(f64::NAN, 0.8, 1.0);
            test_case(f64::NAN, f64::NAN, 0.0);
        }
    }
}
