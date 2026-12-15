# Simple ANN

This is me messing around with implementing a neural network from scratch as much as possible in Rust.

The initial idea is to have a simple ANN for predicting XOR.

I want to play around with a few different training methods:

- evolutionary(ish)
    - apply randomised perturbations to the parameters and take the best performer from each generation to go forward
- numerical back-prop
    - just central difference the gradients and euler step gradient descent
- analytical back-prop
    - proper analytical back propagation

I am trying to figure this out as I go so this is almost certainly not the best way to do these.
I am also trying to not look up the "proper" methods and see how much of it I can just figure out,
where I have done this before I implement something I have made a note in here.

## Matrices

This repo includes a small implementation for matrices. This is almost certainly not optimised but so far it works.
For the core matrix module the `Matrix` struct is relatively generic, but once I got into the neural network stuff I
decided to go for just `f64` to stop my head from hurting as much.

I saw a cool video where a guy implemented a way to display matrices as a heatmap in the terminal in C (richardvdoost on youtube), this could be
a cool addition (especially for comparing learning methods).

## Neural Network

Each layer is solved using a matrix equation

$X_{i+1} = W_i\vec{a}_i+\vec{b}_i$

After implementing this, I saw online that some peple include the bias as an extra neuron per layer that always has an activation of 1.
While this does seem like an elegant way to include the bias, unless noted here, I have not changed to use this.

The networks are fully connected, I want to find a cool way to visualise them in the temrninal at some point.
