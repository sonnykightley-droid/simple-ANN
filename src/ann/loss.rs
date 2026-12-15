use crate::matrix::Matrix;

pub fn square_loss(predicted: Matrix<f64>, actual: Matrix<f64>) -> anyhow::Result<f64> {
    let mut diff = (actual - predicted)?;
    diff.element_wise(|x| x * x);
    Ok(diff.sum())
}
