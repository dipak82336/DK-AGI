#include "model.h"
#include "dense_layer.h"
#include "text_trainer.h"
#include "logic_generator.h"
#include <iostream>
#include <string>

void train_math() {
    std::cout << "=== Math Training (Adam Optimizer) ===" << std::endl;
    
    NeuralTrainer trainer(4);
    auto data = LogicGenerator::get_all_data(0, 0);
    trainer.load_raw_data(data);
    
    // Heavy duty training to break bias
    trainer.train(1000, 0.001);
}

void solve_math() {
    std::cout << "=== Neural Math Solver ===" << std::endl;
    
    NeuralTrainer trainer(4);
    trainer.load_vocab("logic_vocab.txt");
    
    std::string line;
    while (true) {
        std::cout << "\nEnter equation (e.g. '2+2', '9*9') or 'exit': ";
        if (!std::getline(std::cin, line)) break;
        if (line == "exit") break;
        if (line.empty()) continue;
        
        std::string result = trainer.generate(line, 1);
        std::cout << "Result: " << result << std::endl;
    }
}

int main() {
    while (true) {
        std::cout << "\n=== KalpanaAGI Neural Engine ===" << std::endl;
        std::cout << "1. Train Math (Backpropagation)" << std::endl;
        std::cout << "2. Solve Math (Neural Network)" << std::endl;
        std::cout << "3. Exit" << std::endl;
        std::cout << "Select: ";
        
        std::string line;
        if (!std::getline(std::cin, line)) break;
        
        if (line == "1") train_math();
        else if (line == "2") solve_math();
        else if (line == "3") break;
    }
    return 0;
}
