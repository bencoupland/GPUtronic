# GPUtronic — Makefile (Gold 1.0.0)
# Target: NVIDIA Blackwell RTX 5080 (sm_120), CUDA 12.8

NVCC = /usr/local/cuda-12.8/bin/nvcc
ARCH = -arch=sm_120
OPTIMIZATION = -O3
COMMON_FLAGS = $(ARCH) $(OPTIMIZATION) -Iinclude -Xcompiler "-Wall -Wextra" -lineinfo --use_fast_math
LIBS = -lm -lpthread
BUILD_DIR = build

HOSTCC ?= gcc
HOSTCFLAGS = -Wall -Wextra -O2 -Iinclude

.PHONY: all gold lib demo watch check dyno step run transfer transfer-check episode episode-check episode-proof show host-check sim sim-check pmsample pm-membound clean help

all: gold lib demo

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)
	@mkdir -p results

# ---- Gold reference binary (self-contained CLI) ----
gold: $(BUILD_DIR)/gputronic_gold

$(BUILD_DIR)/gputronic_law.o: src/gputronic_law.c include/gputronic_law.h | $(BUILD_DIR)
	$(HOSTCC) $(HOSTCFLAGS) -c -o $@ src/gputronic_law.c

$(BUILD_DIR)/gputronic_gold: src/gputronic_gold.cu include/gputronic.h include/gputronic_law.h $(BUILD_DIR)/gputronic_law.o | $(BUILD_DIR)
	@echo "[GPUtronic] Building Gold 1.0.0..."
	$(NVCC) $(COMMON_FLAGS) -o $@ src/gputronic_gold.cu $(BUILD_DIR)/gputronic_law.o $(LIBS)
	@echo "[GPUtronic] Built: $@"

# ---- Static library (same translation unit exports the C API) ----
lib: $(BUILD_DIR)/libgputronic_gold.a

$(BUILD_DIR)/libgputronic_gold.a: src/gputronic_gold.cu include/gputronic.h include/gputronic_law.h $(BUILD_DIR)/gputronic_law.o | $(BUILD_DIR)
	@echo "[GPUtronic] Building libgputronic_gold.a..."
	$(NVCC) $(COMMON_FLAGS) -c -o $(BUILD_DIR)/gputronic_gold.o src/gputronic_gold.cu
	# Strip main for the library object: rebuild with -DGPUTRONIC_NO_MAIN
	$(NVCC) $(COMMON_FLAGS) -DGPUTRONIC_NO_MAIN -c -o $(BUILD_DIR)/gputronic_gold_lib.o src/gputronic_gold.cu
	ar rcs $@ $(BUILD_DIR)/gputronic_gold_lib.o $(BUILD_DIR)/gputronic_law.o
	@echo "[GPUtronic] Built: $@"

# ---- Example demo linking the library ----
demo: $(BUILD_DIR)/gputronic_demo

$(BUILD_DIR)/gputronic_demo: examples/gold_demo.c $(BUILD_DIR)/libgputronic_gold.a include/gputronic.h | $(BUILD_DIR)
	@echo "[GPUtronic] Building gold demo..."
	$(NVCC) $(COMMON_FLAGS) -o $@ examples/gold_demo.c -L$(BUILD_DIR) -lgputronic_gold $(LIBS)
	@echo "[GPUtronic] Built: $@"

# ---- Watchable Gold closed-loop (same binary as demo) ----
watch: demo
	./$(BUILD_DIR)/gputronic_demo

# ---- Transfer plant (cooperative GEMM tiles; Gold 1.0 stays frozen) ----
transfer: $(BUILD_DIR)/gputronic_transfer

$(BUILD_DIR)/gputronic_transfer: src/gputronic_transfer.cu $(BUILD_DIR)/libgputronic_gold.a include/gputronic.h | $(BUILD_DIR)
	@echo "[GPUtronic] Building transfer plant..."
	$(NVCC) $(COMMON_FLAGS) -o $@ src/gputronic_transfer.cu -L$(BUILD_DIR) -lgputronic_gold $(LIBS)
	@echo "[GPUtronic] Built: $@"

transfer-check: transfer
	./$(BUILD_DIR)/gputronic_transfer check

# ---- Episode plant (launch-complete GEMM; Gold 1.0 stays frozen) ----
episode: $(BUILD_DIR)/gputronic_episode

$(BUILD_DIR)/gputronic_episode: src/gputronic_episode.cu $(BUILD_DIR)/libgputronic_gold.a include/gputronic.h | $(BUILD_DIR)
	@echo "[GPUtronic] Building episode plant..."
	$(NVCC) $(COMMON_FLAGS) -o $@ src/gputronic_episode.cu -L$(BUILD_DIR) -lgputronic_gold $(LIBS)
	@echo "[GPUtronic] Built: $@"

episode-check: episode
	./$(BUILD_DIR)/gputronic_episode check

episode-proof: episode
	./$(BUILD_DIR)/gputronic_episode proof

# ---- Show: full-speed rate, SM-count map, closed loop, release ----
show: $(BUILD_DIR)/gputronic_show
	./$(BUILD_DIR)/gputronic_show

$(BUILD_DIR)/gputronic_show: src/gputronic_show.cu $(BUILD_DIR)/libgputronic_gold.a include/gputronic.h | $(BUILD_DIR)
	@echo "[GPUtronic] Building show..."
	$(NVCC) $(COMMON_FLAGS) -o $@ src/gputronic_show.cu -L$(BUILD_DIR) -lgputronic_gold $(LIBS)
	@echo "[GPUtronic] Built: $@"

# ---- Test gates ----
check: gold
	./$(BUILD_DIR)/gputronic_gold check

# CPU-only. Does not call nvcc and does not include a CUDA header.
host-check: $(BUILD_DIR)/gputronic_law.o tests/test_gputronic_law.c include/gputronic_law.h
	$(HOSTCC) $(HOSTCFLAGS) -o $(BUILD_DIR)/test_gputronic_law tests/test_gputronic_law.c $(BUILD_DIR)/gputronic_law.o -lm
	./$(BUILD_DIR)/test_gputronic_law

# Host-only plant. Does not call nvcc.
sim: $(BUILD_DIR)/gputronic_sim
	./$(BUILD_DIR)/gputronic_sim

sim-check: $(BUILD_DIR)/gputronic_sim
	./$(BUILD_DIR)/gputronic_sim --check

$(BUILD_DIR)/gputronic_sim: src/gputronic_sim.c $(BUILD_DIR)/gputronic_law.o include/gputronic_law.h | $(BUILD_DIR)
	$(HOSTCC) $(HOSTCFLAGS) -o $@ src/gputronic_sim.c $(BUILD_DIR)/gputronic_law.o -lm

# PM Sampling reader. Separate process. Off unless this binary is run.
CUPTI_LIB = -L/usr/local/cuda-12.8/targets/x86_64-linux/lib -lcupti -lcuda
pmsample: $(BUILD_DIR)/pmsample

$(BUILD_DIR)/pmsample: tests/pmsample.cu | $(BUILD_DIR)
	$(NVCC) $(COMMON_FLAGS) -o $@ tests/pmsample.cu $(CUPTI_LIB) -Xlinker -rpath -Xlinker /usr/local/cuda-12.8/targets/x86_64-linux/lib

# Memory-bound stream. Does not link the law.
pm-membound: $(BUILD_DIR)/pm_membound

$(BUILD_DIR)/pm_membound: tests/pm_membound.cu | $(BUILD_DIR)
	$(NVCC) $(COMMON_FLAGS) -o $@ tests/pm_membound.cu

dyno: gold
	./$(BUILD_DIR)/gputronic_gold dyno

step: gold
	./$(BUILD_DIR)/gputronic_gold step

run: gold
	./$(BUILD_DIR)/gputronic_gold run 30

clean:
	@echo "[GPUtronic] Cleaning build artifacts..."
	rm -rf $(BUILD_DIR)
	@echo "[GPUtronic] Clean complete"

help:
	@echo "GPUtronic Gold 1.0.0"
	@echo ""
	@echo "  make gold           - build ./build/gputronic_gold"
	@echo "  make lib            - build ./build/libgputronic_gold.a"
	@echo "  make demo           - build watchable Gold closed-loop example"
	@echo "  make watch          - build and run the 30s Gold watch demo"
	@echo "  make check          - Gold dyno + closed-loop gate"
	@echo "  make host-check    - CPU-only law tests (no nvcc, no GPU)"
	@echo "  make sim           - host plant, three cases (no nvcc, no GPU)"
	@echo "  make sim-check     - primary tolerances and a smoke of the other two"
	@echo "  make pmsample      - CUPTI PM Sampling reader (not linked into Gold)"
	@echo "  make pm-membound   - standalone streaming kernel"
	@echo "  make transfer       - cooperative GEMM plant (Gold frozen)"
	@echo "  make transfer-check - transfer dyno + closed-loop gate"
	@echo "  make transfer && ./build/gputronic_transfer mask"
	@echo "  make episode        - launch-complete GEMM plant (Gold frozen)"
	@echo "  make show           - ceiling, width map, loop, release"
	@echo "  make episode-check  - episode dyno + closed-loop gate"
	@echo "  make episode-proof - reference run, counting cost, open-loop hold, stock PI"
	@echo "  make dyno           - Gold SM-count → rate sweep"
	@echo "  make run            - 30s Gold closed-loop free-run"
	@echo "  make clean"
