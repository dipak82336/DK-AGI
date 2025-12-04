CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Iinclude

SRC_DIR = src
BUILD_DIR = build
TEST_DIR = tests

# Source files
SRCS = $(wildcard $(SRC_DIR)/*.cpp)
ALL_OBJS = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))
# Exclude main.o for library linking (tests)
LIB_OBJS = $(filter-out $(BUILD_DIR)/main.o, $(ALL_OBJS))

# Test files
TEST_SRCS = $(wildcard $(TEST_DIR)/*.cpp)
TEST_EXES = $(patsubst $(TEST_DIR)/%.cpp, $(BUILD_DIR)/%, $(TEST_SRCS))

# Main executable
MAIN_EXE = $(BUILD_DIR)/kalpana

# Targets
all: $(MAIN_EXE) $(TEST_EXES)

# Compile source objects
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Link main executable
$(MAIN_EXE): $(ALL_OBJS)
	$(CXX) $(CXXFLAGS) $(ALL_OBJS) -o $@

# Compile tests
$(BUILD_DIR)/test_%: $(TEST_DIR)/test_%.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@

clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/*.exe $(MAIN_EXE) $(TEST_EXES)
