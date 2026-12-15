use crate::{ann::network::Network, matrix::matrix::Matrix};

pub struct EvolutionConfigs {
    pub generation_count: usize,
    pub generation_size: usize,
    pub batch_count: usize,
    pub batch_size: usize,
    pub random_noise_std: f64,
    pub activation: fn(f64) -> f64,
    pub training_generator: fn(usize, usize) -> (Vec<Matrix<f64>>, Vec<Matrix<f64>>),
    pub loss_function: fn(Matrix<f64>, Matrix<f64>) -> anyhow::Result<f64>,
}

pub fn evolve(network: Network, config: EvolutionConfigs) -> anyhow::Result<Network> {
    let mut best = network;

    for g in 0..config.generation_count {
        println!("generation: {g}");
        let generation = build_generation(
            best,
            config.generation_size,
            config.random_noise_std,
            config.activation,
        )?;
        let (values, labels) = (config.training_generator)(config.batch_count, config.batch_size);
        let mut losses: Vec<f64> = vec![0.0; generation.len()];

        for (value, label) in values.iter().zip(labels.iter()) {
            for (loss, child) in losses.iter_mut().zip(generation.iter()) {
                let prediction = child.forward_eval(value.clone())?;
                *loss += (config.loss_function)(prediction, label.clone())?;
            }
        }

        let winner_idx = losses
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
            .ok_or_else(|| anyhow::Error::msg("generation was empty"))?;

        best = generation.into_iter().nth(winner_idx).unwrap();
    }

    Ok(best)
}

fn build_generation(
    parent: Network,
    size: usize,
    dev: f64,
    activation: fn(f64) -> f64,
) -> anyhow::Result<Vec<Network>> {
    let mut generation: Vec<Network> = Vec::with_capacity(size);
    let (p_weights, p_biases) = parent.params();

    for _ in 0..size {
        let c_weights = p_weights
            .iter()
            .map(|w| perturb(w, dev))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let c_biases = p_biases
            .iter()
            .map(|b| perturb(b, dev))
            .collect::<anyhow::Result<Vec<_>>>()?;

        generation.push(Network::new(c_weights, c_biases, activation)?);
    }

    Ok(generation)
}

fn perturb(mat: &Matrix<f64>, dev: f64) -> anyhow::Result<Matrix<f64>> {
    let (rows, cols) = mat.shape();

    let perturbation = Matrix::<f64>::random(rows, cols, -dev..dev);

    (mat.clone() + perturbation).map_err(anyhow::Error::new)
}
