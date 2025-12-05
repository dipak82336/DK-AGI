# DK-AGI

## Build and Run Instructions

### Prerequisites
- C++17 compatible compiler (e.g., g++)
- Make

### Build
To compile the project and tests, run:
```bash
make
```
This will create executables in the `build/` directory.

### Run Tests
To run the tests:
```bash
./build/test_matrix
./build/test_neural
./build/test_tokenizer
```

### Run Application
To run the main application:
```bash
./build/kalpana
```

### Commands used for setup and testing
```bash
mkdir -p build
mkdir -p data
# Moved logic_model.kalpana and logic_vocab.txt to data/
make
./build/test_matrix
./build/test_neural
./build/test_tokenizer
./build/kalpana
```
