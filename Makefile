CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -I. -Isrc -std=c++17 -D_CRT_SECURE_NO_WARNINGS
CC = gcc
CFLAGS = -O3 -Wall -Wextra -I. -Isrc -std=c11 -D_CRT_SECURE_NO_WARNINGS
NVCC = nvcc
NVCCFLAGS = -O3 -I. -Isrc -std=c++17 -D_CRT_SECURE_NO_WARNINGS -lineinfo
LDFLAGS = -lm

SRC_C = src/common.c \
        src/stages/s1_preprocess.c \
        src/stages/s2_keypoints.c \
        src/stages/s3_descriptors.c \
        src/stages/s4_matching.c \
        src/stages/s5_homography.c \
        src/stages/s6_warp_blend.c

OBJ_C = $(SRC_C:.c=.o)

SRC_CPP = src/main.cpp

SRC_CU = src/cuda/v1_basic.cu \
         src/cuda/v2_memory_fusion.cu \
         src/cuda/v3_pinned_streams.cu \
         src/cuda/cuda_pipeline.cu

ifeq ($(OS),Windows_NT)
    TARGET = stitch.exe
    CPU_EXTRA = -static
    RM = del /Q /F
    NVCC_EXISTS := $(shell where $(NVCC) 2>NUL)
    GPU_CC :=
else
    TARGET = stitch
    CPU_EXTRA =
    RM = rm -f
    NVCC_EXISTS := $(shell command -v $(NVCC) 2>/dev/null)
    GPU_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.')
endif

ifneq ($(strip $(GPU_CC)),)
    CUDA_ARCH = -arch=sm_$(GPU_CC)
else
    CUDA_ARCH = -gencode arch=compute_75,code=sm_75 \
                -gencode arch=compute_80,code=sm_80 \
                -gencode arch=compute_89,code=sm_89 \
                -gencode arch=compute_75,code=compute_75
endif

.PHONY: all cuda cpu clean

ifneq ($(strip $(NVCC_EXISTS)),)
all: cuda
else
all: cpu
endif

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

cuda: $(OBJ_C) $(SRC_CPP) $(SRC_CU)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(OBJ_C) $(SRC_CPP) $(SRC_CU) -o $(TARGET) $(LDFLAGS)

cpu: $(SRC_C) $(SRC_CPP)
	$(CXX) $(CXXFLAGS) $(CPU_EXTRA) -DCPU_ONLY $(SRC_C) $(SRC_CPP) -o $(TARGET) $(LDFLAGS)

clean:
	-$(RM) $(TARGET) $(OBJ_C)
