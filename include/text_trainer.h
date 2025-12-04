#ifndef TEXT_TRAINER_H
#define TEXT_TRAINER_H

#include "tokenizer.h"
#include "model.h"
#include "dense_layer.h"
#include "matrix.h"
#include <vector>
#include <string>
#include <memory>

class NeuralTrainer {
private:
    Tokenizer tokenizer;
    int window_size;
    int vocab_size;
    
    std::vector<std::vector<int>> training_inputs;
    std::vector<int> training_targets;
    
    std::unique_ptr<Model> model;

    Matrix get_input_vector(const std::vector<int>& sequence);
    Matrix get_target_vector(int target_id);
    int get_predicted_token(const Matrix& output);

public:
    NeuralTrainer(int window_size = 4);
    
    void load_raw_data(const std::vector<std::string>& raw_data);
    void load_vocab(const std::string& filename);
    
    // Training with Adam
    void train(int max_epochs = 100, double lr = 0.001);
    
    std::string generate(const std::string& seed, int length = 1);
    
    int get_vocab_size() const { return vocab_size; }
};

using TextTrainer = NeuralTrainer;

#endif // TEXT_TRAINER_H
