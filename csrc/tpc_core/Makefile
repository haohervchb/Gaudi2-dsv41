# Standalone Gaudi2 TPC-C Kernel Suite Makefile (CPU-only)
TPC_CLANG   ?= /opt/habanalabs/bin/tpc-clang
ARCH        ?= gaudi2
TPC_FLAGS   ?= -march=$(ARCH) -O2 -Wall -Werror -I.
BUILD_DIR   := build

SRCS := $(sort $(wildcard direct_*.c))
OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(SRCS))
ASMS := $(patsubst %.c,$(BUILD_DIR)/%.s,$(SRCS))

.PHONY: all asm manifest test clean

all: manifest

manifest:
	python3 build_direct_kernels.py --arch $(ARCH)

test: manifest
	g++ -std=c++20 -O2 -Wall -Wextra -Werror test_abi_cpu.cpp -o $(BUILD_DIR)/test_abi_cpu
	$(BUILD_DIR)/test_abi_cpu $(BUILD_DIR)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.c direct_math.h | $(BUILD_DIR)
	$(TPC_CLANG) $(TPC_FLAGS) -c $< -o $@

$(BUILD_DIR)/%.s: %.c direct_math.h | $(BUILD_DIR)
	$(TPC_CLANG) $(TPC_FLAGS) -S $< -o $@

asm: $(ASMS)

clean:
	rm -rf $(BUILD_DIR)
