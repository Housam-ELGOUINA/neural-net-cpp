#ifndef NEURAL_NET_H
#define NEURAL_NET_H

#include <vector>
#include <cmath>

// Simple feedforward neural network with one hidden layer
// Trained using backpropagation + gradient descent

class NeuralNet {
public:
    NeuralNet(int input_size, int hidden_size, int output_size, double lr = 0.1);

    // forward pass: returns output layer activations
    std::vector<double> forward(const std::vector<double>& input);

    // train one sample: input -> expected output
    double train(const std::vector<double>& input, const std::vector<double>& expected);

    void print_weights() const;

private:
    int input_size;
    int hidden_size;
    int output_size;
    double learning_rate;

    // weights: w1[hidden][input], w2[output][hidden]
    std::vector<std::vector<double>> w1, w2;

    // biases
    std::vector<double> b1, b2;

    // last activations (stored for backprop)
    std::vector<double> hidden_out;
    std::vector<double> output_out;
    std::vector<double> last_input;

    double sigmoid(double x);
    double sigmoid_deriv(double x);  // derivative of sigmoid given sigmoid output
    void init_weights();
};

#endif
