# hybrid-search-trace
#
#   make data    fetch + extract + embed + prepare + train + pack + vector lists
#   make vector  run disk-ivfpq's ivfpq_topk and save data/vector_top100.tsv
#   make bench   measure BM25 / RRF / re-rank, write traces/ and bench/bench.json
#   make serve   serve the viewer and live traces on 127.0.0.1:8080
#   make load    threaded load test with p50/p99 and the server's peak RSS
#   make check   1k-document acceptance (no network, no model, no dump)
#   make clean   remove build/, check/, traces/ and bench/
#
# The engine in $(ENGINE) is a tool dependency, not a copy. `make engine` runs
# the engine's own `make`; this project builds the packed index with
# index_train + index_pack, takes the vector list from ivfpq_topk, and links
# no engine source into build/hybridd or build/hybrid_bench. The engine is
# pinned at commit a8dccca. This project needs GNU make 4.3 or newer (grouped
# targets) and the engine's toolchain: g++ with C++20, AVX2 and pthreads. On
# this machine that is WSL2 Ubuntu 22.04.

ENGINE ?= ../disk-ivfpq
ENGINE_BUILD := $(ENGINE)/build
PYTHON ?= python3
CXX ?= g++
AR ?= ar

BUILD := build
DATA := data
CHECK := check

CXXFLAGS := -std=c++20 -O3 -g -Wall -Wextra -Werror -mavx2 -fno-exceptions \
            -fno-rtti -fno-omit-frame-pointer -pthread
CPPFLAGS := -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64
LDLIBS :=

SRCS := $(wildcard src/*.cpp)
LIB_SRCS := $(filter-out src/hybridd.cpp src/hybrid_bench.cpp,$(SRCS))
LIB_OBJS := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(LIB_SRCS))
DEPS := $(LIB_OBJS:.o=.d) $(BUILD)/obj/hybridd.d $(BUILD)/obj/hybrid_bench.d
LIB := $(BUILD)/libhybrid.a

.PHONY: all engine data vector bench serve load check clean

all: $(BUILD)/hybridd $(BUILD)/hybrid_bench

$(LIB): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(BUILD)/hybridd: $(BUILD)/obj/hybridd.o $(LIB)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIB) $(LDLIBS)

$(BUILD)/hybrid_bench: $(BUILD)/obj/hybrid_bench.o $(LIB)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIB) $(LDLIBS)

$(BUILD)/obj/%.o: src/%.cpp | $(BUILD)/obj
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/obj:
	mkdir -p $@

# The engine's own make puts index_train, index_pack and ivfpq_topk in
# $(ENGINE)/build. Rules that run them have `engine` as an order-only
# prerequisite, so a clean tree builds the engine first.
engine:
	$(MAKE) -C $(ENGINE) all

# --- data -------------------------------------------------------------------
# Each script skips its own work when its outputs exist, so a rerun is cheap;
# deleting one output reruns its step.
$(DATA)/docs.tsv $(DATA)/queries.tsv &: scripts/fetch_corpus.py
	$(PYTHON) scripts/fetch_corpus.py --out $(DATA)

$(DATA)/embeddings.npy $(DATA)/query_embeddings.npy &: $(DATA)/docs.tsv \
                                                          $(DATA)/queries.tsv \
                                                          scripts/embed.py
	$(PYTHON) scripts/embed.py --out $(DATA)

$(DATA)/vectors.vset $(DATA)/queries.vset $(DATA)/groundtruth.igt \
$(DATA)/groundtruth.tsv $(DATA)/manifest.json &: $(DATA)/embeddings.npy \
                          $(DATA)/query_embeddings.npy scripts/prepare.py
	DISK_IVFPQ=$(abspath $(ENGINE)) $(PYTHON) scripts/prepare.py --out $(DATA)

$(DATA)/train.ivfpq: $(DATA)/vectors.vset | engine
	$(ENGINE_BUILD)/index_train --vectors $< --out $@ --nlist 512 --m 48 \
	  --kpq 256 --iterations 10 --pq-iterations 8 --seed 7 --ram-budget-mb 3072

$(DATA)/index.ivfpq: $(DATA)/train.ivfpq | engine
	$(ENGINE_BUILD)/index_pack --train $< --out $@

# The vector top-100 is the engine tool's TSV table; the script saves its key
# block and rows as-is and adds the engine commit and paths.
$(DATA)/vector_top100.tsv: $(DATA)/index.ivfpq $(DATA)/vectors.vset \
                           $(DATA)/queries.vset scripts/vector_topk.py | engine
	$(PYTHON) scripts/vector_topk.py --tool $(abspath $(ENGINE_BUILD)/ivfpq_topk) \
	  --engine-repo $(abspath $(ENGINE)) --index $< --vectors $(DATA)/vectors.vset \
	  --queries $(DATA)/queries.vset --out $@ --k 100 --nprobe 8

data: $(DATA)/index.ivfpq $(DATA)/vector_top100.tsv
vector: $(DATA)/vector_top100.tsv

# --- measured runs ----------------------------------------------------------
bench: all $(DATA)/vector_top100.tsv $(DATA)/groundtruth.tsv
	$(BUILD)/hybrid_bench --docs $(DATA)/docs.tsv --queries $(DATA)/queries.tsv \
	  --embeddings $(DATA)/embeddings.npy --query-embeddings $(DATA)/query_embeddings.npy \
	  --vector-topk $(DATA)/vector_top100.tsv --groundtruth $(DATA)/groundtruth.tsv \
	  --traces traces --bench-out bench/bench.json

serve: all $(DATA)/vector_top100.tsv $(DATA)/groundtruth.tsv
	$(BUILD)/hybridd --docs $(DATA)/docs.tsv --queries $(DATA)/queries.tsv \
	  --embeddings $(DATA)/embeddings.npy --query-embeddings $(DATA)/query_embeddings.npy \
	  --vector-topk $(DATA)/vector_top100.tsv --groundtruth $(DATA)/groundtruth.tsv \
	  --traces traces --live-script scripts/live_vector.py \
	  --live-model $(DATA)/model --live-python $(PYTHON) --port 8080 --threads 4

load: all $(DATA)/vector_top100.tsv $(DATA)/groundtruth.tsv
	$(PYTHON) scripts/loadtest.py --server $(BUILD)/hybridd --data $(DATA) \
	  --threads 8 --clients 8 --requests 2000

# --- the 1k-document acceptance --------------------------------------------
$(CHECK)/docs.tsv $(CHECK)/queries.tsv $(CHECK)/embeddings.npy \
$(CHECK)/query_embeddings.npy &: scripts/make_small.py
	$(PYTHON) scripts/make_small.py --out $(CHECK)

$(CHECK)/vectors.vset $(CHECK)/queries.vset $(CHECK)/groundtruth.igt \
$(CHECK)/groundtruth.tsv $(CHECK)/manifest.json &: $(CHECK)/embeddings.npy \
                          $(CHECK)/query_embeddings.npy scripts/prepare.py
	DISK_IVFPQ=$(abspath $(ENGINE)) $(PYTHON) scripts/prepare.py --out $(CHECK)

$(CHECK)/train.ivfpq: $(CHECK)/vectors.vset | engine
	$(ENGINE_BUILD)/index_train --vectors $< --out $@ --nlist 32 --m 48 \
	  --kpq 256 --iterations 3 --pq-iterations 3 --seed 7 --ram-budget-mb 512

$(CHECK)/index.ivfpq: $(CHECK)/train.ivfpq | engine
	$(ENGINE_BUILD)/index_pack --train $< --out $@

$(CHECK)/vector_top100.tsv: $(CHECK)/index.ivfpq $(CHECK)/vectors.vset \
                            $(CHECK)/queries.vset scripts/vector_topk.py | engine
	$(PYTHON) scripts/vector_topk.py --tool $(abspath $(ENGINE_BUILD)/ivfpq_topk) \
	  --engine-repo $(abspath $(ENGINE)) --index $< --vectors $(CHECK)/vectors.vset \
	  --queries $(CHECK)/queries.vset --out $@ --k 100 --nprobe 8

$(CHECK)/traces/.done: $(CHECK)/index.ivfpq $(CHECK)/vector_top100.tsv \
                       $(CHECK)/groundtruth.tsv $(BUILD)/hybrid_bench
	$(BUILD)/hybrid_bench --docs $(CHECK)/docs.tsv --queries $(CHECK)/queries.tsv \
	  --embeddings $(CHECK)/embeddings.npy \
	  --query-embeddings $(CHECK)/query_embeddings.npy \
	  --vector-topk $(CHECK)/vector_top100.tsv --groundtruth $(CHECK)/groundtruth.tsv \
	  --traces $(CHECK)/traces --bench-out $(CHECK)/bench.json \
	  --k 10 --depth 100 --repeat 1
	touch $@

check: $(CHECK)/traces/.done $(BUILD)/hybridd | engine
	$(PYTHON) scripts/check.py --data $(CHECK) --server $(BUILD)/hybridd \
	  --topk $(abspath $(ENGINE_BUILD)/ivfpq_topk) --engine $(abspath $(ENGINE))

clean:
	rm -rf $(BUILD) $(CHECK) traces bench

-include $(DEPS)
