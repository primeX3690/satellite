CXX     ?= g++
CXXSTD  := -std=c++17
WARN    := -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Werror
OPT     := -O3 -march=native -fPIC
OMP     := $(shell echo 'int main(){}' | $(CXX) -fopenmp -x c++ - -o /dev/null 2>/dev/null && echo -fopenmp)
INC     := -Iinclude
SRC     := src/cfar.cpp src/screen.cpp src/propagate.cpp
BUILD   ?= build

all: $(BUILD)/libopc_dsp.so $(BUILD)/test_dsp

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libopc_dsp.so: $(SRC) include/opc_dsp.h | $(BUILD)
	$(CXX) $(CXXSTD) $(OPT) $(OMP) -shared $(WARN) $(INC) $(SRC) -o $@

$(BUILD)/test_dsp: $(SRC) tests/test_dsp.cpp include/opc_dsp.h | $(BUILD)
	$(CXX) $(CXXSTD) -O2 $(OMP) $(WARN) $(INC) $(SRC) tests/test_dsp.cpp -o $@

test: $(BUILD)/test_dsp
	$(BUILD)/test_dsp

sanitize: | $(BUILD)
	$(CXX) $(CXXSTD) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(WARN) $(INC) $(SRC) tests/test_dsp.cpp -o $(BUILD)/test_dsp_asan
	$(BUILD)/test_dsp_asan

cppcheck:
	cppcheck --enable=warning,performance,portability --error-exitcode=1 --inline-suppr -q $(INC) src tests

clean:
	rm -rf $(BUILD)

.PHONY: all test sanitize cppcheck clean
