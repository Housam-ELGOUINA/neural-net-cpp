#include <iostream>
#include <vector>
#include <iomanip>
#include "neural_net.h"

// Train a neural net to learn the XOR function
// XOR truth table:
//   0 XOR 0 = 0
//   0 XOR 1 = 1
//   1 XOR 0 = 1
//   1 XOR 1 = 0

int main() {
    NeuralNet net(2, 4, 1, 0.5);

    // XOR dataset
    std::vector<std::vector<double>> inputs = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    std::vector<std::vector<double>> targets = {
        {0}, {1}, {1}, {0}
    };

    int epochs = 10000;
    std::cout << "Training on XOR for " << epochs << " epochs...\n";

    for (int epo = 0; epo < epochs; epo++) {
        double total_loss = 0.0;
        for (int i = 0; i < (int)inputs.size(); i++)
            total_loss += net.train(inputs[i], targets[i]);

        if (epo % 1000 == 0)
            std::cout << "Epoch " << std::setw(5) << epo
                      << " | Loss: " << std::fixed << std::setprecision(6)
                      << total_loss << "\n";
    }

    std::cout << "\n--- Results after training ---\n";
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < (int)inputs.size(); i++) {
        std::vector<double> out = net.forward(inputs[i]);
        std::cout << "Input: [" << inputs[i][0] << ", " << inputs[i][1] << "] "
                  << "-> Output: " << out[0]
                  << "  (expected: " << targets[i][0] << ")\n";
    }

    std::cout << "\n";
    net.print_weights();

    return 0;
}
