#include "logic_generator.h"
#include <sstream>

// Number words - just raw tokens, NO values attached
static const std::string num_words[] = {
    "zero", "one", "two", "three", "four", 
    "five", "six", "seven", "eight", "nine"
};

std::vector<std::string> LogicGenerator::get_all_data(int unused1, int unused2) {
    std::vector<std::string> data;
    
    // Generate ALL possible variations systematically
    for (int a = 0; a <= 9; ++a) {
        for (int b = 0; b <= 9; ++b) {
            std::string num_a_digit = std::to_string(a);
            std::string num_a_word = num_words[a];
            std::string num_b_digit = std::to_string(b);
            std::string num_b_word = num_words[b];
            
            // Addition: 4 variations per pair
            int sum = a + b;
            data.push_back(num_a_digit + " + " + num_b_digit + " = " + std::to_string(sum));
            data.push_back(num_a_digit + " plus " + num_b_word + " = " + std::to_string(sum));
            data.push_back(num_a_word + " + " + num_b_digit + " = " + std::to_string(sum));
            data.push_back(num_a_word + " plus " + num_b_word + " = " + std::to_string(sum));
            
            // Subtraction: 4 variations per pair
            int diff = a - b;
            data.push_back(num_a_digit + " - " + num_b_digit + " = " + std::to_string(diff));
            data.push_back(num_a_digit + " minus " + num_b_word + " = " + std::to_string(diff));
            data.push_back(num_a_word + " - " + num_b_digit + " = " + std::to_string(diff));
            data.push_back(num_a_word + " minus " + num_b_word + " = " + std::to_string(diff));
            
            // Multiplication: 4 variations per pair
            int prod = a * b;
            data.push_back(num_a_digit + " * " + num_b_digit + " = " + std::to_string(prod));
            data.push_back(num_a_digit + " times " + num_b_word + " = " + std::to_string(prod));
            data.push_back(num_a_word + " * " + num_b_digit + " = " + std::to_string(prod));
            data.push_back(num_a_word + " times " + num_b_word + " = " + std::to_string(prod));
        }
    }
    
    // 10 x 10 x 3 ops x 4 variations = 1200 samples
    return data;
}
