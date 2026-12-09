NVCC   ?= nvcc
ARCH   ?= sm_89
FLAGS  := -O3 -std=c++17 -arch=$(ARCH) -Iinclude -lineinfo
COMMON := src/cpu_reference.cpp src/inputs.cpp src/timing.cu
HDRS   := $(wildcard include/*.h) bench/report.h
BINS   := bench_v1 bench_v2 bench_v3 bench_v4 bench_v5 bandwidth

all: $(BINS)

bench_v1: bench/bench_v1.cu src/v1_naive.cu $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bench_v2: bench/bench_v2.cu src/v1_naive.cu src/v2_coalesced.cu $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bench_v3: bench/bench_v3.cu src/v1_naive.cu src/v2_coalesced.cu src/v3_coarsened.cu $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bench_v4: bench/bench_v4.cu src/v1_naive.cu src/v2_coalesced.cu src/v3_coarsened.cu src/v4_paged_attn.cu src/paged_cache.cpp $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bench_v5: bench/bench_v5.cu src/v1_naive.cu src/v2_coalesced.cu src/v3_coarsened.cu src/v4_paged_attn.cu src/v5_fused.cu src/paged_cache.cpp $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bench_v6: bench/bench_v6.cu src/v6_multi_gpu.cu src/v5_fused.cu src/paged_cache.cpp $(COMMON) $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

bandwidth: bench/bandwidth.cu src/timing.cu $(HDRS)
	$(NVCC) $(FLAGS) $(filter %.cu %.cpp,$^) -o $@

regs:
	$(NVCC) $(FLAGS) -Xptxas -v -c src/v1_naive.cu -o /dev/null
	$(NVCC) $(FLAGS) -Xptxas -v -c src/v2_coalesced.cu -o /dev/null
	$(NVCC) $(FLAGS) -Xptxas -v -c src/v3_coarsened.cu -o /dev/null
	$(NVCC) $(FLAGS) -Xptxas -v -c src/v4_paged_attn.cu -o /dev/null
	$(NVCC) $(FLAGS) -Xptxas -v -c src/v5_fused.cu -o /dev/null

clean:
	rm -f $(BINS) bench_v6

.PHONY: all regs clean