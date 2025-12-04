#include "text_trainer.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>
#include <random>
#include <algorithm>

NeuralTrainer::NeuralTrainer(int w_size) : window_size(w_size), vocab_size(0) {}

void NeuralTrainer::load_raw_data(const std::vector<std::string>& raw_data) {
    training_inputs.clear();
    training_targets.clear();
    
    std::string combined_text;
    for (const auto& line : raw_data) {
        combined_text += line + " ";
    }
    tokenizer.train(combined_text);
    vocab_size = tokenizer.get_vocab_size();
    
    for (const auto& line : raw_data) {
        std::vector<int> encoded = tokenizer.encode(line);
        if (encoded.size() < 2) continue;
        
        int target = encoded.back();
        std::vector<int> input_seq(encoded.begin(), encoded.end() - 1);
        
        while (input_seq.size() < (size_t)window_size) {
            input_seq.insert(input_seq.begin(), 0);
        }
        if (input_seq.size() > (size_t)window_size) {
            input_seq.erase(input_seq.begin(), input_seq.end() - window_size);
        }
        
        training_inputs.push_back(input_seq);
        training_targets.push_back(target);
    }
    
    std::cout << "Data Loaded. Vocab: " << vocab_size 
              << ", Samples: " << training_inputs.size() << std::endl;
}

void NeuralTrainer::load_vocab(const std::string& filename) {
    if (tokenizer.load(filename)) {
        vocab_size = tokenizer.get_vocab_size();
        std::cout << "Vocab Loaded. Size: " << vocab_size << std::endl;
    }
}

Matrix NeuralTrainer::get_input_vector(const std::vector<int>& sequence) {
    int input_dim = window_size * vocab_size;
    Matrix input(1, input_dim, 0.0);
    for (int i = 0; i < window_size; ++i) {
        int token_id = sequence[i];
        if (token_id >= 0 && token_id < vocab_size) {
            input.at(0, i * vocab_size + token_id) = 1.0;
        }
    }
    return input;
}

Matrix NeuralTrainer::get_target_vector(int target_id) {
    Matrix target(1, vocab_size, 0.0);
    if (target_id >= 0 && target_id < vocab_size) {
        target.at(0, target_id) = 1.0;
    }
    return target;
}

int NeuralTrainer::get_predicted_token(const Matrix& output) {
    int max_idx = 0;
    double max_val = output.at(0, 0);
    for (int i = 1; i < output.cols; ++i) {
        if (output.at(0, i) > max_val) {
            max_val = output.at(0, i);
            max_idx = i;
        }
    }
    return max_idx;
}

// ADAM TRAINING with MINI-BATCHING
void NeuralTrainer::train(int max_epochs, double lr) {
    if (training_inputs.empty()) {
        std::cerr << "No training data!" << std::endl;
        return;
    }

    std::cout << "\n=== ADAM OPTIMIZER TRAINING (Mini-Batch 32) ===" << std::endl;
    std::cout << "Architecture: Input -> 1024 -> 1024 -> Output" << std::endl;
    
    int input_dim = window_size * vocab_size;
    int output_dim = vocab_size;
    int batch_size = 32;
    
    model = std::make_unique<Model>();
    model->add_layer(std::make_unique<DenseLayer>(input_dim, 1024, ActivationType::RELU));
    model->add_layer(std::make_unique<DenseLayer>(1024, 1024, ActivationType::RELU));
    model->add_layer(std::make_unique<DenseLayer>(1024, output_dim, ActivationType::SOFTMAX));
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::vector<size_t> indices(training_inputs.size());
    for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;
    
    double current_lr = lr;
    
    for (int epoch = 0; epoch < max_epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), gen);
        
        double total_loss = 0.0;
        int correct = 0;
        int batch_count = 0;
        
        for (size_t i = 0; i < training_inputs.size(); ++i) {
            size_t idx = indices[i];
            
            Matrix input = get_input_vector(training_inputs[idx]);
            Matrix target = get_target_vector(training_targets[idx]);
            
            Matrix output = model->forward(input);
            
            if (get_predicted_token(output) == training_targets[idx]) correct++;
            
            // Accumulate gradients
            double loss = model->backward(target);
            total_loss += loss;
            batch_count++;
            
            // Update weights every batch_size
            if (batch_count >= batch_size) {
                model->update_weights(current_lr);
                batch_count = 0;
            }
        }
        
        // Update remaining gradients
        if (batch_count > 0) {
            model->update_weights(current_lr);
        }
        
        double accuracy = (double)correct / training_inputs.size() * 100;
        
        if (epoch % 10 == 0 || epoch < 10) {
            std::cout << "Epoch " << epoch << " | Loss: " << (total_loss / training_inputs.size())
                      << " | Accuracy: " << accuracy << "%" << std::endl;
        }
        
        if (accuracy >= 99.0) {
            std::cout << "99%+ Accuracy at Epoch " << epoch << "!" << std::endl;
            break;
        }
    }
    
    int correct = 0;
    for (size_t i = 0; i < training_inputs.size(); ++i) {
        Matrix input = get_input_vector(training_inputs[i]);
        Matrix output = model->forward(input);
        if (get_predicted_token(output) == training_targets[i]) correct++;
    }
    double final_acc = (double)correct / training_inputs.size() * 100;
    std::cout << "Final: " << final_acc << "%" << std::endl;
    
    model->save("logic_model.kalpana");
    tokenizer.save("logic_vocab.txt");
    std::cout << "Model saved." << std::endl;
}

std::string NeuralTrainer::generate(const std::string& seed, int length) {
    if (!model) {
        model = std::make_unique<Model>();
        int input_dim = window_size * vocab_size;
        int output_dim = vocab_size;
        
        model->add_layer(std::make_unique<DenseLayer>(input_dim, 1024, ActivationType::RELU));
        model->add_layer(std::make_unique<DenseLayer>(1024, 1024, ActivationType::RELU));
        model->add_layer(std::make_unique<DenseLayer>(1024, output_dim, ActivationType::SOFTMAX));
        
        if (!model->load("logic_model.kalpana")) {
            return "Error: Model not loaded.";
        }
    }
    
    std::string formatted = seed;
    while (!formatted.empty() && std::isspace(formatted.back())) formatted.pop_back();
    if (formatted.find('=') == std::string::npos) {
        formatted += " =";
    }
    
    std::vector<int> window = tokenizer.encode(formatted);
    while (window.size() < (size_t)window_size) window.insert(window.begin(), 0);
    if (window.size() > (size_t)window_size) window.erase(window.begin(), window.end() - window_size);
    
    std::string result = formatted;
    for (int i = 0; i < length; ++i) {
        Matrix input = get_input_vector(window);
        Matrix output = model->forward(input);
        int next_token = get_predicted_token(output);
        result += " " + tokenizer.get_word(next_token);
        window.erase(window.begin());
        window.push_back(next_token);
    }
    return result;
}
