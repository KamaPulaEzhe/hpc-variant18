ARCH = sm_60
HOST_COMP = mpicc
NVCC ?= nvcc
CXX = g++
GPU_BIN ?= main_gpu

CUDA_FLAGS = -O3 -std=c++11
CPU_FLAGS = -O3 -std=c++11 -Wall -Wextra -DHPC_GPU_BENCH
POWER_FLAGS = -mcpu=power8 -fno-signed-zeros -fno-trapping-math -fassociative-math

.PHONY: all cpu force_gpu_build
all: $(GPU_BIN)
cpu: gpu_seq gpu_mpi gpu_omp gpu_hybrid

$(GPU_BIN): main_gpu.cu gpu_geometry.h problem.h Makefile force_gpu_build
	OMPI_CC=$(CXX) $(NVCC) $(CUDA_FLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $< -o $@

gpu_seq: main.cpp problem.h
	$(CXX) $(CPU_FLAGS) $< -o $@

gpu_omp: main_omp.cpp problem.h
	$(CXX) $(CPU_FLAGS) -fopenmp $< -o $@

gpu_mpi: main_mpi.cpp problem.h
	OMPI_CXX=$(CXX) mpicxx $(CPU_FLAGS) $< -o $@

gpu_hybrid: main_hybrid.cpp problem.h
	OMPI_CXX=$(CXX) mpicxx $(CPU_FLAGS) $(POWER_FLAGS) -fopenmp $< -o $@
