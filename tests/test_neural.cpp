#include "model.h"
#include "dense_layer.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <filesystem>

// Helper to check if two doubles are close
bool is_close(double a, double b, double epsilon = 1e-5) {
    return std::abs(a - b) < epsilon;
}

void test_forward_pass() {
    std::cout << "Testing Forward Pass..." << std::endl;

    Model model;
    // Input: 2, Hidden: 3 (ReLU), Output: 1 (Sigmoid)
    model.add_layer(std::make_unique<DenseLayer>(2, 3, ActivationType::RELU));
    model.add_layer(std::make_unique<DenseLayer>(3, 1, ActivationType::SIGMOID));

    Matrix input(1, 2);
    input.at(0, 0) = 0.5;
    input.at(0, 1) = -0.5;

    Matrix output = model.forward(input);

    assert(output.rows == 1);
    assert(output.cols == 1);

    // Output of Sigmoid is in [0, 1]
    assert(output.at(0, 0) >= 0.0 && output.at(0, 0) <= 1.0);

    std::cout << "Output: " << output.at(0, 0) << std::endl;
    std::cout << "Passed!" << std::endl;
}

void test_activations() {
    std::cout << "Testing Activations..." << std::endl;

    // Softmax
    {
        Model model;
        model.add_layer(std::make_unique<DenseLayer>(2, 3, ActivationType::SOFTMAX));
        Matrix input(1, 2);
        input.at(0, 0) = 1.0;
        input.at(0, 1) = 1.0;
        Matrix output = model.forward(input);

        double sum = 0.0;
        for(int i=0; i<3; ++i) sum += output.at(0, i);
        assert(is_close(sum, 1.0));
    }

    std::cout << "Passed!" << std::endl;
}

void test_backpropagation() {
    std::cout << "Testing Backpropagation..." << std::endl;

    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::SIGMOID));

    Matrix input(1, 2);
    input.at(0, 0) = 0.1;
    input.at(0, 1) = 0.2;

    Matrix target(1, 2);
    target.at(0, 0) = 0.0;
    target.at(0, 1) = 1.0;

    // Initial weights
    std::vector<double> initial_genome = model.get_genome();

    // Forward and Backward
    model.forward(input);
    model.backward(target);
    model.update_weights(0.1);

    std::vector<double> updated_genome = model.get_genome();

    // Check if weights changed
    bool changed = false;
    for(size_t i=0; i<initial_genome.size(); ++i) {
        if (!is_close(initial_genome[i], updated_genome[i])) {
            changed = true;
            break;
        }
    }
    assert(changed && "Weights should update after training step");

    std::cout << "Passed!" << std::endl;
}

void test_genome_manipulation() {
    std::cout << "Testing Genome Manipulation..." << std::endl;

    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::NONE));

    // 2x2 weights + 2 biases = 6 parameters
    int param_count = model.get_total_parameter_count();
    assert(param_count == 6);

    std::vector<double> new_genome = {1, 2, 3, 4, 5, 6};
    model.set_genome(new_genome);

    std::vector<double> retrieved = model.get_genome();
    for(size_t i=0; i<new_genome.size(); ++i) {
        assert(retrieved[i] == new_genome[i]);
    }

    std::cout << "Passed!" << std::endl;
}

void test_save_load() {
    std::cout << "Testing Save/Load..." << std::endl;

    std::string filename = "test_model.kalpana";

    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::RELU));

    // Randomize weights by running a dummy update or setting genome
    std::vector<double> genome = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    model.set_genome(genome);

    assert(model.save(filename));

    Model model2;
    model2.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::RELU));
    assert(model2.load(filename));

    std::vector<double> genome2 = model2.get_genome();
    for(size_t i=0; i<genome.size(); ++i) {
        assert(is_close(genome[i], genome2[i]));
    }

    // Cleanup
    std::remove(filename.c_str());

    std::cout << "Passed!" << std::endl;
}

int main() {
    try {
        test_forward_pass();
        test_activations();
        test_backpropagation();
        test_genome_manipulation();
        test_save_load();
        std::cout << "All Neural tests passed successfully!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test Failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
