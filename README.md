# Neural Network from Scratch (C++)

A simple feedforward neural network implemented entirely in C++ without any external libraries. Built to understand how backpropagation and gradient descent actually work under the hood.

## Features

- Configurable architecture: set input size, hidden layer size, output size
- Sigmoid activation function with analytical derivative
- Backpropagation with gradient descent
- Trained and tested on the XOR problem

## Build & Run

```bash
make
./neural_net
```

Expected output after 10000 epochs:

```
Input: [0, 0] -> Output: 0.0312  (expected: 0)
Input: [0, 1] -> Output: 0.9701  (expected: 1)
Input: [1, 0] -> Output: 0.9698  (expected: 1)
Input: [1, 1] -> Output: 0.0289  (expected: 0)
```

## How It Works

1. **Forward Pass** — compute activations layer by layer using the sigmoid function
2. **Loss** — mean squared error between prediction and target
3. **Backprop** — compute gradients using chain rule, propagate error backwards
4. **Weight Update** — gradient descent step on all weights and biases

## What I Learned

- How matrix multiplications map to neuron activations
- Why vanishing gradients happen with sigmoid at extreme values
- The difference between learning rate too high (diverges) vs too low (slow convergence)

## Possible Extensions

- Add a second hidden layer
- Implement ReLU activation
- Load training data from a CSV file
- Export/import weights for model persistence
