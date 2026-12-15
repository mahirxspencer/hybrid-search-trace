// The hybrid index: own-code BM25, the vector list produced by disk-ivfpq's
// `ivfpq_topk` tool, reciprocal-rank fusion, an exact re-rank and the
// per-query trace.
//
// The engine is a tool dependency only. `ivfpq_topk` ranks the vector list
// (ADC search over the packed IVF-PQ index) and prints, for each retained id,
// the ADC distance and the exact FP32 distance. `scripts/vector_topk.py` runs
// the tool over the query set and saves its key block and TSV rows in
// `vector_top100.tsv`; `open` reads that file, so every vector rank in a
// trace is the engine tool's rank, not a second implementation.
//
// Per query:
//   1. BM25 top-`depth` (this project's own implementation, src/bm25.cpp).
//   2. The vector top-`depth` rows from the tool's output.
//   3. RRF: score(d) = sum over lists L containing d of 1 / (rrf_k + rank_L(d)),
//      1-based ranks, ties broken by smaller doc id. The fused list is the
//      whole union of the two lists (up to 2 * depth documents), in RRF order.
//   4. Exact re-rank: the fused list sorted by (exact distance asc, doc asc),
//      where the exact distance is accumulated sequentially in FP32 from the
//      saved embeddings, the same arithmetic as the vector set scan.
//
// The trace keeps both orders (`rrf.hits`, `rerank.hits`) and the RRF terms of
// every fused document, so a rank can be checked by hand from one JSON file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bm25.h"

namespace hst {

struct Query {
  uint32_t id = 0;
  std::string title;
  std::string text;
};

struct Config {
  uint32_t k = 10;       // final results (first k of the re-ranked order)
  uint32_t depth = 100;  // rows requested from each list
  double rrf_k = 60.0;
  Bm25Config bm25;
};

// One row of the engine tool's TSV table.
struct VectorHit {
  uint32_t doc = 0;
  uint32_t rank = 0;  // 1-based rank from ivfpq_topk
  float adc = 0.0f;
  float exact = 0.0f;
};

struct FusedHit {
  uint32_t doc = 0;
  double score = 0.0;
  int bm25_rank = 0;  // 0 when the document is not in the BM25 list
  int vector_rank = 0;
  double bm25_term = 0.0;    // 1/(rrf_k + bm25_rank), 0 when absent
  double vector_term = 0.0;  // 1/(rrf_k + vector_rank), 0 when absent
  double bm25_score = 0.0;
  float adc = 0.0f;
  float exact = 0.0f;
  int gt_rank = 0;  // 1-based rank in the exact vector truth; 0 when absent
};

struct Result {
  std::vector<std::string> query_terms;
  std::vector<Bm25Hit> bm25;
  std::vector<VectorHit> vector;
  std::vector<FusedHit> fused;     // whole union, RRF order
  std::vector<uint32_t> reranked;  // indices into `fused`, exact order
};

// One fresh run of the engine tool for a typed query: its rows plus the tool's
// run keys (topk.total_ms and friends) for the trace's engine block.
struct LiveVectorList {
  std::vector<VectorHit> hits;
  uint32_t topk_k = 0;
  uint32_t nprobe = 0;
  uint64_t rows = 0;
  uint32_t min_rows_per_query = 0;
  uint64_t short_queries = 0;
  uint64_t scanned_vectors = 0;
  double total_ms = 0.0;
};

// A typed query: the text, its embedding (dim() floats), the fresh vector list
// and the exact vector top-k over the whole corpus for that embedding.
struct LiveQuery {
  std::string text;
  std::vector<float> embedding;
  LiveVectorList vector;
  std::vector<uint32_t> ground_truth;
};

class HybridIndex {
 public:
  struct Worker {
    Bm25Scratch scratch;
  };

  HybridIndex();
  ~HybridIndex();

  HybridIndex(const HybridIndex&) = delete;
  HybridIndex& operator=(const HybridIndex&) = delete;

  // Loads docs.tsv, queries.tsv, the two .npy embedding files, the saved
  // ivfpq_topk output and the exact ground truth. No engine library is linked.
  bool open(const std::string& docs_path, const std::string& queries_path,
            const std::string& embeddings_path, const std::string& query_embeddings_path,
            const std::string& vector_topk_path, const std::string& groundtruth_path,
            char* err, size_t err_cap);

  bool make_worker(Worker* worker, char* err, size_t err_cap) const;

  // BM25 alone, through the same code the fused path runs.
  bool search_bm25(uint32_t query_id, const Config& config, Worker* worker,
                   std::vector<std::string>* terms, std::vector<Bm25Hit>* out,
                   char* err, size_t err_cap) const;

  // BM25 list + vector list from the tool + RRF + exact re-rank.
  bool search(uint32_t query_id, const Config& config, Worker* worker, Result* out,
              char* err, size_t err_cap);

  // Deterministic trace document for one result. The same index, query and
  // config produce the same bytes, which lets `make check` compare a file
  // written by the benchmark with the server's response.
  std::string trace_json(uint32_t query_id, const Config& config,
                         const Result& result) const;

  // Exact top-k documents over the whole corpus for one embedding, ordered by
  // (sequential FP32 squared L2 asc, doc asc). Used for a live query's
  // ground truth and gt_rank.
  bool exact_topk_live(const std::vector<float>& embedding, uint32_t k,
                       std::vector<uint32_t>* out, char* err, size_t err_cap) const;

  // BM25 on live.text, the live tool rows, RRF and exact re-rank.
  bool search_live(const LiveQuery& live, const Config& config, Worker* worker, Result* out,
                   char* err, size_t err_cap) const;

  // Trace for a live query: same keys as trace_json, with query.id null,
  // query.live true and the engine block describing the one tool run.
  std::string trace_json_live(const LiveQuery& live, const Config& config,
                              const Result& result) const;

  const std::vector<Document>& documents() const noexcept { return documents_; }
  const std::vector<Query>& queries() const noexcept { return queries_; }
  const Bm25Index& bm25() const noexcept { return bm25_; }
  uint32_t dim() const noexcept { return dim_; }
  uint32_t nprobe() const noexcept { return nprobe_; }
  uint32_t tool_k() const noexcept { return tool_k_; }
  const std::string& engine_commit() const noexcept { return engine_commit_; }
  const std::string& engine_repo() const noexcept { return engine_repo_; }
  const std::string& tool_path() const noexcept { return tool_path_; }
  uint64_t tool_index_bytes() const noexcept { return index_bytes_; }
  uint64_t tool_rows() const noexcept { return tool_rows_; }
  uint32_t tool_rows_per_query_min() const noexcept { return min_rows_; }
  uint64_t tool_short_queries() const noexcept { return short_queries_; }
  uint64_t tool_scanned_vectors() const noexcept { return scanned_vectors_; }
  double tool_total_ms() const noexcept { return total_ms_; }
  uint64_t index_nlist() const noexcept { return nlist_; }
  uint64_t index_m() const noexcept { return m_; }
  uint64_t index_kpq() const noexcept { return kpq_; }
  uint64_t index_ntotal() const noexcept { return ntotal_; }
  const std::vector<uint32_t>& ground_truth(uint32_t query_id) const noexcept {
    return ground_truth_[query_id];
  }

  // The exact FP32 squared L2 of one corpus vector, sequential over the
  // dimension exactly like the engine's exact scan.
  float exact_distance(uint32_t doc, const float* query) const noexcept;

  // A saved key of the tool file (index.path, vectors.path, ...).
  const std::string& tool_value(const char* key) const;

 private:
  // The fields of a trace that differ between a saved query and a live one.
  struct TraceView {
    bool live = false;
    const Query* query = nullptr;         // saved query; null when live
    const std::string* text = nullptr;    // live text
    const float* query_vector = nullptr;
    const std::vector<uint32_t>* ground_truth = nullptr;
    uint32_t topk_k = 0;
    uint32_t nprobe = 0;
    uint64_t rows = 0;
    uint64_t queries = 0;
    uint32_t min_rows = 0;
    uint64_t short_queries = 0;
    uint64_t scanned = 0;
    double total_ms = 0.0;
  };

  bool load_documents(const std::string& path, char* err, size_t err_cap);
  bool load_queries(const std::string& path, char* err, size_t err_cap);
  bool load_embeddings(const std::string& path, uint32_t expected_rows,
                       std::vector<float>* out, char* err, size_t err_cap);
  bool load_vector_topk(const std::string& path, char* err, size_t err_cap);
  bool load_ground_truth(const std::string& path, char* err, size_t err_cap);

  // RRF over result->bm25 and result->vector, exact distances and the exact
  // re-rank. `query` is dim() floats; `truth` is the exact vector top-k.
  void fuse_and_rerank(Result* result, const float* query,
                       const std::vector<uint32_t>& truth, const Config& config) const;
  std::string trace_body(const TraceView& view, const Config& config,
                         const Result& result) const;

  std::vector<Document> documents_;
  std::vector<Query> queries_;
  Bm25Index bm25_;

  // Corpus and query embeddings, row-major float32, loaded from the .npy
  // files the embedder saved.
  std::vector<float> vectors_;
  std::vector<float> query_vectors_;
  uint32_t dim_ = 0;

  std::vector<std::vector<VectorHit>> vector_lists_;
  std::vector<std::vector<uint32_t>> ground_truth_;
  std::vector<std::pair<std::string, std::string>> tool_keys_;
  std::unordered_map<std::string, std::string> tool_map_;

  std::string engine_commit_;
  std::string engine_repo_;
  std::string tool_path_;
  uint32_t nprobe_ = 0;
  uint32_t tool_k_ = 0;
  uint64_t index_bytes_ = 0;
  uint64_t tool_rows_ = 0;
  uint32_t min_rows_ = 0;
  uint64_t short_queries_ = 0;
  uint64_t scanned_vectors_ = 0;
  double total_ms_ = 0.0;
  uint64_t nlist_ = 0;
  uint64_t m_ = 0;
  uint64_t kpq_ = 0;
  uint64_t ntotal_ = 0;
};

}  // namespace hst
