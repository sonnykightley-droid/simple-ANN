use xor_ml::matrix::Matrix;

fn main() {
    let m = Matrix::new(vec![vec![10, 0], vec![2, 3]]).unwrap();

    print!("{:?}", m);
}
