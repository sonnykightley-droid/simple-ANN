use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

use crate::matrix::matrix::Matrix;

fn qualify(x1: f64, x2: f64) -> f64 {
    let right = x1 > 0.5;
    let top = x2 > 0.5;

    match right ^ top {
        true => 1f64,
        false => 0f64,
    }
}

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

pub fn generate_batches_with_rng<R: Rng>(
    batch_size: usize,
    batch_count: usize,
    rng: &mut R,
) -> (Vec<Matrix<f64>>, Vec<Matrix<f64>>) {
    let mut inp: Vec<Matrix<f64>> = Vec::with_capacity(batch_count);
    let mut out: Vec<Matrix<f64>> = Vec::with_capacity(batch_count);

    for _ in 0..batch_count {
        let mut batch_in: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
        let mut batch_out: Vec<f64> = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let x1 = rng.random_range(0f64..1f64);
            let x2 = rng.random_range(0f64..1f64);

            batch_in.push(vec![x1, x2]);
            batch_out.push(qualify(x1, x2));
        }

        inp.push(Matrix::new(batch_in).unwrap().transpose());
        out.push(Matrix::new(vec![batch_out]).unwrap());
    }

    (inp, out)
}

pub fn generate_batches(
    batch_size: usize,
    batch_count: usize,
) -> (Vec<Matrix<f64>>, Vec<Matrix<f64>>) {
    let mut rng = rand::rng();
    generate_batches_with_rng(batch_size, batch_count, &mut rng)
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

    mod generate {
        use super::*;

        #[test]
        fn empty_input_returns_empty_vectors() {
            let mut rng = StdRng::seed_from_u64(12);
            let (inp, out) = generate_with_rng(0, &mut rng);

            assert!(inp.is_empty());
            assert!(out.is_empty());
        }

        #[test]
        fn deterministic_with_same_seed() {
            let mut rng_a = StdRng::seed_from_u64(56);
            let mut rng_b = StdRng::seed_from_u64(56);

            let (inp_a, out_a) = generate_with_rng(50, &mut rng_a);
            let (inp_b, out_b) = generate_with_rng(50, &mut rng_b);

            assert_eq!(inp_a, inp_b);
            assert_eq!(out_a, out_b);
        }

        #[test]
        fn shapes_bounds_and_labels_match_qualify() {
            let mut rng = StdRng::seed_from_u64(88);
            let n = 100;
            let (inp, out) = generate_with_rng(n, &mut rng);

            assert_eq!(inp.len(), n);
            assert_eq!(out.len(), n);

            for (mat, &label) in inp.iter().zip(out.iter()) {
                assert_eq!(mat.shape(), (2, 1));

                let x1 = mat.element(0, 0).unwrap();
                let x2 = mat.element(1, 0).unwrap();

                assert!((0.0..1.0).contains(&x1));
                assert!((0.0..1.0).contains(&x2));
                assert_eq!(label, qualify(x1, x2));
                assert!(label == 0.0 || label == 1.0);
            }
        }

        #[test]
        fn approximate_balance_on_large_sample() {
            let mut rng = StdRng::seed_from_u64(123345);
            let n = 10000;
            let (_, out) = generate_with_rng(n, &mut rng);

            let ones = out.iter().filter(|&&v| v == 1.0).count();
            let ratio = ones as f64 / n as f64;
            assert!(
                (0.45..0.55).contains(&ratio),
                "unexpected ratio of ones: {ratio}"
            );
        }
    }

    mod generate_batches {
        use super::*;

        #[test]
        fn no_batches_gives_empty_vectors() {
            let mut rng = StdRng::seed_from_u64(12340);
            let (inp, out) = generate_batches_with_rng(100, 0, &mut rng);

            assert!(inp.is_empty());
            assert!(out.is_empty());
        }

        #[test]
        fn deterministic_with_same_seed() {
            let mut rng_a = StdRng::seed_from_u64(17);
            let mut rng_b = StdRng::seed_from_u64(17);

            let (inp_a, out_a) = generate_batches_with_rng(10, 10, &mut rng_a);
            let (inp_b, out_b) = generate_batches_with_rng(10, 10, &mut rng_b);

            assert_eq!(inp_a, inp_b);
            assert_eq!(out_a, out_b);
        }

        #[test]
        fn shapes_bounds_and_labels_match_qualify() {
            let mut rng = StdRng::seed_from_u64(9038475);
            let batch_count = 60;
            let batch_size = 25;
            let (inp, out) = generate_batches_with_rng(batch_size, batch_count, &mut rng);

            assert_eq!(inp.len(), batch_count);
            assert_eq!(out.len(), batch_count);

            for (mat, label_mat) in inp.iter().zip(out.iter()) {
                assert_eq!(mat.shape(), (2, batch_size));

                for i in 0..batch_size {
                    let x1 = mat.element(0, i).unwrap();
                    let x2 = mat.element(1, i).unwrap();
                    let label = label_mat.element(0, i).unwrap();

                    assert!((0.0..1.0).contains(&x1));
                    assert!((0.0..1.0).contains(&x2));
                    assert_eq!(label, qualify(x1, x2));
                    assert!(label == 0.0 || label == 1.0);
                }
            }
        }

        #[test]
        fn approximate_balance_on_large_sample() {
            let mut rng = StdRng::seed_from_u64(29038);
            let batch_size = 100;
            let batch_count = 10000;
            let (_, out) = generate_batches_with_rng(batch_size, batch_count, &mut rng);

            let mut avg = 0f64;
            for mat in out.iter() {
                avg += mat.sum();
            }

            avg /= (batch_size * batch_count) as f64;

            assert!(
                (0.45..0.55).contains(&avg),
                "unexpected ratio of ones: {avg}"
            );
        }
    }
}
