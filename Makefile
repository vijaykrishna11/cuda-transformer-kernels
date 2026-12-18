# Build the standalone benchmark (needs nvcc + cuBLAS) and the CPU emulator tests (needs g++ >= 12).
#
#   make                 # build/bench for the GPU in this machine (ARCH=native)
#   make ARCH=sm_75      # cross-compile for a T4
#   make emu-test        # check kernel logic on the CPU, no GPU needed
#   make bench-run       # build and run all benchmarks, CSV in results/

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
ARCH      ?= native
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo -arch=$(ARCH) -Iinclude
LDFLAGS   ?= -lcublas
CXX       ?= g++

SRC  := src/gemm.cu src/norm.cu src/attention.cu
HDRS := $(wildcard include/ctk/*.h include/ctk/*.cuh)

.PHONY: all bench-run emu-test clean

all: build/bench

build:
	mkdir -p build

build/bench: bench/bench.cu $(SRC) $(HDRS) | build
	$(NVCC) $(NVCCFLAGS) bench/bench.cu $(SRC) -o $@ $(LDFLAGS)

build/emu_test: tests/emu/test_emu.cpp tests/emu/emu.h $(SRC) $(HDRS) | build
	$(CXX) -std=c++20 -O1 -pthread -DCTK_EMULATE -Iinclude -Wall -Wno-unknown-pragmas \
	  -x c++ $(SRC) -x none tests/emu/test_emu.cpp -o $@

emu-test: build/emu_test
	./build/emu_test

bench-run: build/bench
	mkdir -p results
	./build/bench --csv results/bench.csv

clean:
	rm -rf build
