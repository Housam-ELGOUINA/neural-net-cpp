#include "neural_net.h"
#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cmath>

NeuralNet::NeuralNet(int input_size, int hidden_size, int output_size, double lr)
    : input_size(input_size), hidden_size(hidden_size),
      output_size(output_size), learning_rate(lr)
{
    srand(42); 
    init_weights();
}

void NeuralNet::init_weights() {
    w1.assign(hidden_size, std::vector<double>(input_size));
    w2.assign(output_size, std::vector<double>(hidden_size));
    b1.assign(hidden_size, 0.0);
    b2.assign(output_size, 0.0);

    for (int i = 0; i < hidden_size; i++)
        for (int j = 0; j < input_size; j++)
            w1[i][j] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;

    for (int i = 0; i < output_size; i++)
        for (int j = 0; j < hidden_size; j++)
            w2[i][j] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

double NeuralNet::sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double NeuralNet::sigmoid_deriv(double x) {
    return x * (1.0 - x);
}

std::vector<double> NeuralNet::forward(const std::vector<double>& input) {
    last_input = input;

    // hidden layer
    hidden_out.resize(hidden_size);
    for (int i = 0; i < hidden_size; i++) {
        double sum = b1[i];
        for (int j = 0; j < input_size; j++)
            sum += w1[i][j] * input[j];
        hidden_out[i] = sigmoid(sum);
    }

    // output layer
    output_out.resize(output_size);
    for (int i = 0; i < output_size; i++) {
        double sum = b2[i];
        for (int j = 0; j < hidden_size; j++)
            sum += w2[i][j] * hidden_out[j];
        output_out[i] = sigmoid(sum);
    }

    return output_out;
}

double NeuralNet::train(const std::vector<double>& input, const std::vector<double>& expected) {
    forward(input);

    // compute output layer error
    std::vector<double> output_delta(output_size);
    double total_loss = 0.0;
    for (int i = 0; i < output_size; i++) {
        double err = expected[i] - output_out[i];
        total_loss += err * err;
        output_delta[i] = err * sigmoid_deriv(output_out[i]);
    }

    std::vector<double> hidden_delta(hidden_size, 0.0);
    for (int j = 0; j < hidden_size; j++) {
        double err = 0.0;
        for (int i = 0; i < output_size; i++)
            err += output_delta[i] * w2[i][j];
        hidden_delta[j] = err * sigmoid_deriv(hidden_out[j]);
    }

    for (int i = 0; i < output_size; i++) {
        for (int j = 0; j < hidden_size; j++)
            w2[i][j] += learning_rate * output_delta[i] * hidden_out[j];
        b2[i] += learning_rate * output_delta[i];
    }

    for (int i = 0; i < hidden_size; i++) {
        for (int j = 0; j < input_size; j++)
            w1[i][j] += learning_rate * hidden_delta[i] * last_input[j];
        b1[i] += learning_rate * hidden_delta[i];
    }

    return 0.5 * total_loss; // MSE loss
}

void NeuralNet::print_weights() const {
    std::cout << "=== W1 (hidden layer weights) ===\n";
    for (int i = 0; i < hidden_size; i++) {
        for (int j = 0; j < input_size; j++)
            std::cout << w1[i][j] << " ";
        std::cout << "| b=" << b1[i] << "\n";
    }
    std::cout << "=== W2 (output layer weights) ===\n";
    for (int i = 0; i < output_size; i++) {
        for (int j = 0; j < hidden_size; j++)
            std::cout << w2[i][j] << " ";
        std::cout << "| b=" << b2[i] << "\n";
    }
}
