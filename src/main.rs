use xor_ml::matrix::Matrix;

fn main() {
    let weights = Matrix::<f64>::random(2, 2, 0f64..1f64);
    println!("->> weights");
    println!("{:?}", weights);

    let inp = Matrix::new(vec![vec![0f64], vec![1f64]]).unwrap();
    println!("->> input");
    println!("{:?}", inp);

    let z1 = (weights * inp).unwrap();

    println!("{:?}", z1);
}
