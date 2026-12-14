use xor_ml::matrix::Matrix;

fn main() {
    let weights = Matrix::<f64>::random(2, 2, 0f64..1f64);
    println!("->> weights");
    println!("{:?}", weights);

    let biases = Matrix::<f64>::random(2, 1, 0f64..1f64);
    println!("->> biases");
    println!("{:?}", biases);

    let inp = Matrix::new(vec![vec![0f64], vec![1f64]]).unwrap();
    println!("->> input");
    println!("{:?}", inp);

    let z1 = (weights * inp).unwrap() + biases;

    println!("{:?}", z1.unwrap());
}
