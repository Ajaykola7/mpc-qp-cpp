CXX      ?= c++
CXXFLAGS ?= -O2
WARNINGS := -Wall -Wextra -Wpedantic -Wshadow -Wconversion
ALL_FLAGS := -std=c++17 $(WARNINGS) -Iinclude $(CXXFLAGS)
HEADERS  := $(wildcard include/mpc/*.hpp) tests/check.hpp

.PHONY: all test sanitize study bench clean

all: build/test_mpc build/study build/bench

build:
	mkdir -p build

results:
	mkdir -p results

build/test_mpc: tests/test_mpc.cpp $(HEADERS) | build
	$(CXX) $(ALL_FLAGS) -Itests $< -o $@

build/test_sanitize: tests/test_mpc.cpp $(HEADERS) | build
	$(CXX) -std=c++17 $(WARNINGS) -Iinclude -Itests -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< -o $@

build/study: apps/study.cpp $(HEADERS) | build
	$(CXX) $(ALL_FLAGS) $< -o $@

build/bench: apps/bench.cpp $(HEADERS) | build
	$(CXX) $(ALL_FLAGS) $< -o $@

# Unit tests.
test: build/test_mpc
	./build/test_mpc

# The same tests under AddressSanitizer and UndefinedBehaviorSanitizer.
sanitize: build/test_sanitize
	./build/test_sanitize

# The closed-loop experiments: writes results/study.json and results/traces.csv.
study: build/study | results
	./build/study results

# Solve times: writes results/bench.json.
bench: build/bench | results
	./build/bench results

clean:
	rm -rf build
