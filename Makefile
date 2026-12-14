NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: wright_gpu

wright_gpu: wright_gpu.cu
	$(NVCC) $(NVCCFLAGS) wright_gpu.cu -o wright_gpu

clean:
	rm -f wright_gpu *.bin
