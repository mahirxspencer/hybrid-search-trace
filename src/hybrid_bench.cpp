// Offline run: measure BM25 alone, the full search (BM25 + RRF + exact
// re-rank) and the engine tool's own vector timing, score each ranking
// against the exact vector ground truth, and write one trace per query.
//
// The vector list is not timed here: it is the saved output of disk-ivfpq's
// `ivfpq_topk` tool, whose own key block reports `topk.total_ms` for the
// query loop. `vector.qps` below is queries / that time. The per-query
// timings cover this project's code: BM25, fusion and the exact re-rank.
// The exact vector top-10 ground truth comes from the exact scan that
// scripts/prepare.py ran over the embeddings; it is a vector-space reference,
// not a human judgement.
//
// `--repeat` runs each timed pass several times and keeps the fastest, because
// host load can only add time. QPS is queries over that pass's wall time;
// p50/p99 are nearest-rank percentiles of its per-query latencies.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "hybrid.h"
#include "json.h"

namespace {

using namespace hst;

constexpr size_t kErrorCap = 512;

struct Args {
  std::string docs = "data/docs.tsv";
  std::string queries = "data/queries.tsv";
  std::string embeddings = "data/embeddings.npy";
  std::string query_embeddings = "data/query_embeddings.npy";
  std::string vector_topk = "data/vector_top100.tsv";
  std::string groundtruth = "data/groundtruth.tsv";
  std::string traces = "traces";
  std::string bench_out = "bench/bench.json";
  uint32_t k = 10;
  uint32_t depth = 100;
  double rrf_k = 60.0;
  uint32_t repeat = 3;
  uint32_t limit_queries = 0;
  bool help = false;
};

void print_usage(const char* program) {
  std::printf(
      "usage: %s [--docs FILE] [--queries FILE] [--embeddings FILE]\n"
      "          [--query-embeddings FILE] [--vector-topk FILE] [--groundtruth FILE]\n"
      "          [--traces DIR] [--bench-out FILE]\n"
      "          [--k 10] [--depth 100] [--rrf-k 60] [--repeat 3] [--limit-queries N]\n"
      "\n"
      "Scores BM25, the fused order and the re-ranked order against the exact\n"
      "vector top-k, prints Recall@k and QPS, and writes one trace per query\n"
      "plus bench/bench.json. The vector list and its timing come from the\n"
      "saved ivfpq_topk output.\n",
      program);
}

bool parse_u32(const char* text, uint32_t* out) noexcept {
  if (text == nullptr || text[0] == '\0' || text[0] == '-') {
    return false;
  }
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || value > 0xFFFFFFFFul) {
    return false;
  }
  *out = static_cast<uint32_t>(value);
  return true;
}

bool parse_double(const char* text, double* out) noexcept {
  if (text == nullptr || text[0] == '\0') {
    return false;
  }
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value)) {
    return false;
  }
  *out = value;
  return true;
}

bool parse_args(int argc, char** argv, Args* out, char* err, size_t err_cap) {
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    const char* value = nullptr;
    const auto take = [&]() -> bool {
      if (i + 1 >= argc) {
        std::snprintf(err, err_cap, "%s requires a value", arg);
        return false;
      }
      value = argv[++i];
      return true;
    };
    const auto take_u32 = [&](uint32_t* field, uint32_t low, uint32_t high,
                              const char* name) -> bool {
      if (!take() || !parse_u32(value, field) || *field < low || *field > high) {
        std::snprintf(err, err_cap, "%s must be in %u..%u", name, low, high);
        return false;
      }
      return true;
    };
    if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
      out->help = true;
      return true;
    }
    if (std::strcmp(arg, "--docs") == 0) {
      if (!take()) return false;
      out->docs = value;
    } else if (std::strcmp(arg, "--queries") == 0) {
      if (!take()) return false;
      out->queries = value;
    } else if (std::strcmp(arg, "--embeddings") == 0) {
      if (!take()) return false;
      out->embeddings = value;
    } else if (std::strcmp(arg, "--query-embeddings") == 0) {
      if (!take()) return false;
      out->query_embeddings = value;
    } else if (std::strcmp(arg, "--vector-topk") == 0) {
      if (!take()) return false;
      out->vector_topk = value;
    } else if (std::strcmp(arg, "--groundtruth") == 0) {
      if (!take()) return false;
      out->groundtruth = value;
    } else if (std::strcmp(arg, "--traces") == 0) {
      if (!take()) return false;
      out->traces = value;
    } else if (std::strcmp(arg, "--bench-out") == 0) {
      if (!take()) return false;
      out->bench_out = value;
    } else if (std::strcmp(arg, "--k") == 0) {
      if (!take_u32(&out->k, 1, 100, "--k")) return false;
    } else if (std::strcmp(arg, "--depth") == 0) {
      if (!take_u32(&out->depth, 1, 100, "--depth")) return false;
    } else if (std::strcmp(arg, "--rrf-k") == 0) {
      if (!take() || !parse_double(value, &out->rrf_k) || out->rrf_k <= 0.0) {
        std::snprintf(err, err_cap, "--rrf-k must be a positive number");
        return false;
      }
    } else if (std::strcmp(arg, "--repeat") == 0) {
      if (!take_u32(&out->repeat, 1, 100, "--repeat")) return false;
    } else if (std::strcmp(arg, "--limit-queries") == 0) {
      if (!take() || !parse_u32(value, &out->limit_queries)) {
        std::snprintf(err, err_cap, "--limit-queries must be an integer >= 0");
        return false;
      }
    } else {
      std::snprintf(err, err_cap, "unknown flag '%s'", arg);
      return false;
    }
  }
  if (out->k > out->depth) {
    std::snprintf(err, err_cap, "--k must not exceed --depth");
    return false;
  }
  return true;
}

double percentile_ms(const std::vector<uint64_t>& sorted, double fraction) {
  if (sorted.empty()) {
    return 0.0;
  }
  size_t index = static_cast<size_t>(fraction * static_cast<double>(sorted.size()));
  if (index >= sorted.size()) {
    index = sorted.size() - 1;
  }
  return static_cast<double>(sorted[index]) / 1e6;
}

struct Timing {
  double qps = 0.0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double mean_ms = 0.0;
  double total_ms = 0.0;
};

Timing summarize(const std::vector<uint64_t>& latencies, uint64_t total_ns) {
  Timing result;
  result.qps = total_ns == 0
                   ? 0.0
                   : static_cast<double>(latencies.size()) /
                         (static_cast<double>(total_ns) / 1e9);
  std::vector<uint64_t> sorted = latencies;
  std::sort(sorted.begin(), sorted.end());
  result.p50_ms = percentile_ms(sorted, 0.50);
  result.p99_ms = percentile_ms(sorted, 0.99);
  result.mean_ms = static_cast<double>(total_ns) / 1e6 /
                   static_cast<double>(latencies.size());
  result.total_ms = static_cast<double>(total_ns) / 1e6;
  return result;
}

uint32_t count_hits(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& truth,
                    uint32_t k) {
  uint32_t hits = 0;
  const size_t limit = std::min<size_t>(k, truth.size());
  for (size_t i = 0; i < ids.size() && i < k; ++i) {
    for (size_t j = 0; j < limit; ++j) {
      if (ids[i] == truth[j]) {
        ++hits;
        break;
      }
    }
  }
  return hits;
}

uint64_t now_ns() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

bool write_file(const std::string& path, const std::string& data, char* err,
                size_t err_cap) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    std::snprintf(err, err_cap, "cannot write %s", path.c_str());
    return false;
  }
  const bool ok = std::fwrite(data.data(), 1, data.size(), file) == data.size();
  std::fclose(file);
  if (!ok) {
    std::snprintf(err, err_cap, "cannot write %s", path.c_str());
  }
  return ok;
}

void make_directory(const std::string& path) {
  ::mkdir(path.c_str(), 0755);
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  char err[kErrorCap] = {};
  if (!parse_args(argc, argv, &args, err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    print_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_usage(argv[0]);
    return 0;
  }

  std::printf("tool=hybrid_bench\n");
  HybridIndex index;
  const uint64_t open_started = now_ns();
  if (!index.open(args.docs, args.queries, args.embeddings, args.query_embeddings,
                  args.vector_topk, args.groundtruth, err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    return 2;
  }
  const double open_ms = static_cast<double>(now_ns() - open_started) / 1e6;
  HybridIndex::Worker worker;
  if (!index.make_worker(&worker, err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    return 2;
  }

  const uint64_t total_queries = index.queries().size();
  const uint64_t queries =
      args.limit_queries == 0 || args.limit_queries > total_queries
          ? total_queries
          : args.limit_queries;
  if (queries == 0) {
    std::fprintf(stderr, "error: no queries to run\n");
    return 2;
  }
  Config config;
  config.k = args.k;
  config.depth = args.depth;
  config.rrf_k = args.rrf_k;
  if (config.depth > index.tool_k()) {
    std::fprintf(stderr, "error: depth %u exceeds the engine tool's top-k %u\n", config.depth,
                 index.tool_k());
    return 2;
  }

  std::printf("corpus.docs=%llu\n", static_cast<unsigned long long>(index.documents().size()));
  std::printf("corpus.vocab=%llu\n", static_cast<unsigned long long>(index.bm25().vocab()));
  std::printf("corpus.avg_tokens=%.3f\n", index.bm25().avg_len());
  std::printf("engine.name=disk-ivfpq\n");
  std::printf("engine.commit=%s\n", index.engine_commit().c_str());
  std::printf("engine.tool=ivfpq_topk\n");
  std::printf("engine.dim=%u\n", index.dim());
  std::printf("engine.nlist=%llu\n", static_cast<unsigned long long>(index.index_nlist()));
  std::printf("engine.m=%llu\n", static_cast<unsigned long long>(index.index_m()));
  std::printf("engine.kpq=%llu\n", static_cast<unsigned long long>(index.index_kpq()));
  std::printf("engine.index_bytes=%llu\n",
              static_cast<unsigned long long>(index.tool_index_bytes()));
  std::printf("index.open_ms=%.3f\n", open_ms);
  std::printf("bench.queries=%llu\n", static_cast<unsigned long long>(queries));
  std::printf("bench.k=%u\n", args.k);
  std::printf("bench.depth=%u\n", args.depth);
  std::printf("bench.nprobe=%u\n", index.nprobe());
  std::printf("bench.rrf_k=%.1f\n", args.rrf_k);
  std::printf("bench.repeat=%u\n", args.repeat);
  std::fflush(stdout);

  // --- BM25 alone -----------------------------------------------------------
  uint64_t bm25_hits = 0;
  Timing bm25_timing;
  for (uint32_t repetition = 0; repetition < args.repeat; ++repetition) {
    std::vector<uint64_t> latencies(static_cast<size_t>(queries), 0);
    uint64_t total = 0;
    uint64_t hits = 0;
    for (uint64_t query = 0; query < queries; ++query) {
      const uint64_t started = now_ns();
      std::vector<std::string> terms;
      std::vector<Bm25Hit> list;
      if (!index.search_bm25(static_cast<uint32_t>(query), config, &worker, &terms, &list, err,
                             sizeof(err))) {
        std::fprintf(stderr, "error: %s\n", err);
        return 2;
      }
      latencies[query] = now_ns() - started;
      total += latencies[query];
      std::vector<uint32_t> ids;
      ids.reserve(list.size());
      for (const Bm25Hit& hit : list) {
        ids.push_back(hit.doc);
      }
      hits += count_hits(ids, index.ground_truth(static_cast<uint32_t>(query)), args.k);
    }
    bm25_hits = hits;
    const Timing timing = summarize(latencies, total);
    if (repetition == 0 || timing.total_ms < bm25_timing.total_ms) {
      bm25_timing = timing;
    }
  }
  const double bm25_recall = static_cast<double>(bm25_hits) /
                             static_cast<double>(queries * args.k);

  // --- BM25 + RRF + exact re-rank ------------------------------------------
  uint64_t rrf_hits = 0;
  uint64_t rerank_hits = 0;
  Timing search_timing;
  for (uint32_t repetition = 0; repetition < args.repeat; ++repetition) {
    std::vector<uint64_t> latencies(static_cast<size_t>(queries), 0);
    uint64_t total = 0;
    uint64_t fused_hits = 0;
    uint64_t exact_hits = 0;
    for (uint64_t query = 0; query < queries; ++query) {
      const uint64_t started = now_ns();
      Result result;
      if (!index.search(static_cast<uint32_t>(query), config, &worker, &result, err,
                        sizeof(err))) {
        std::fprintf(stderr, "error: %s\n", err);
        return 2;
      }
      latencies[query] = now_ns() - started;
      total += latencies[query];
      std::vector<uint32_t> fused_ids;
      fused_ids.reserve(result.fused.size());
      for (const FusedHit& hit : result.fused) {
        fused_ids.push_back(hit.doc);
      }
      std::vector<uint32_t> exact_ids;
      exact_ids.reserve(result.reranked.size());
      for (const uint32_t i : result.reranked) {
        exact_ids.push_back(result.fused[i].doc);
      }
      const std::vector<uint32_t>& truth = index.ground_truth(static_cast<uint32_t>(query));
      fused_hits += count_hits(fused_ids, truth, args.k);
      exact_hits += count_hits(exact_ids, truth, args.k);
    }
    rrf_hits = fused_hits;
    rerank_hits = exact_hits;
    const Timing timing = summarize(latencies, total);
    if (repetition == 0 || timing.total_ms < search_timing.total_ms) {
      search_timing = timing;
    }
  }
  const double rrf_recall = static_cast<double>(rrf_hits) /
                            static_cast<double>(queries * args.k);
  const double rerank_recall = static_cast<double>(rerank_hits) /
                               static_cast<double>(queries * args.k);

  // --- the traces and the vector tool's recall -----------------------------
  make_directory(args.traces);
  Json trace_index;
  trace_index.begin_array();
  uint64_t vector_hits = 0;
  for (uint64_t query = 0; query < queries; ++query) {
    Result result;
    if (!index.search(static_cast<uint32_t>(query), config, &worker, &result, err,
                      sizeof(err))) {
      std::fprintf(stderr, "error: %s\n", err);
      return 2;
    }
    std::vector<uint32_t> ids;
    ids.reserve(result.vector.size());
    for (const VectorHit& hit : result.vector) {
      ids.push_back(hit.doc);
    }
    vector_hits += count_hits(ids, index.ground_truth(static_cast<uint32_t>(query)), args.k);

    const std::string trace = index.trace_json(static_cast<uint32_t>(query), config, result);
    char name[64];
    std::snprintf(name, sizeof(name), "/q%04llu.json",
                  static_cast<unsigned long long>(query));
    if (!write_file(args.traces + name, trace, err, sizeof(err))) {
      std::fprintf(stderr, "error: %s\n", err);
      return 2;
    }
    trace_index.begin_object();
    trace_index.key("id");
    trace_index.u64(query);
    trace_index.key("title");
    trace_index.str(index.queries()[query].title);
    trace_index.key("text");
    trace_index.str(index.queries()[query].text);
    trace_index.end_object();
  }
  trace_index.end_array();
  if (!write_file(args.traces + "/index.json", trace_index.text(), err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    return 2;
  }
  const double vector_recall = static_cast<double>(vector_hits) /
                               static_cast<double>(queries * args.k);

  // The vector tool's own timing covers its query loop (ADC search plus the
  // exact distance of each retained row), over every query the tool ran.
  // The tool ran every query in the query set, so its QPS uses that count
  // even when --limit-queries shortened the other loops.
  const double tool_total_ms = index.tool_total_ms();
  const double tool_queries = static_cast<double>(index.queries().size());
  const double vector_qps = tool_total_ms > 0.0
                                ? tool_queries / (tool_total_ms / 1000.0)
                                : 0.0;
  const double vector_mean_ms = tool_queries == 0.0 ? 0.0 : tool_total_ms / tool_queries;

  std::printf("\nmethod   recall@%u  qps       p50_ms   p99_ms   mean_ms\n", args.k);
  const auto row = [&](const char* name, double recall, const Timing& timing) {
    std::printf("%-8s %.6f  %8.1f  %6.3f  %6.3f  %6.3f\n", name, recall, timing.qps,
                timing.p50_ms, timing.p99_ms, timing.mean_ms);
  };
  row("bm25", bm25_recall, bm25_timing);
  row("rrf", rrf_recall, search_timing);
  row("rerank", rerank_recall, search_timing);
  std::printf("%-8s %.6f  %8.1f  (ivfpq_topk topk.total_ms=%.3f, mean %.3f ms)\n", "vector",
              vector_recall, vector_qps, tool_total_ms, vector_mean_ms);

  Json bench;
  bench.begin_object();
  bench.key("tool");
  bench.str("hybrid_bench");
  bench.key("queries");
  bench.u64(queries);
  bench.key("k");
  bench.u64(args.k);
  bench.key("depth");
  bench.u64(args.depth);
  bench.key("nprobe");
  bench.u64(index.nprobe());
  bench.key("repeat");
  bench.u64(args.repeat);
  bench.key("rrf_k");
  bench.num(config.rrf_k);
  bench.key("bm25");
  bench.begin_object();
  bench.key("k1");
  bench.num(config.bm25.k1);
  bench.key("b");
  bench.num(config.bm25.b);
  bench.end_object();
  bench.key("corpus");
  bench.begin_object();
  bench.key("docs");
  bench.u64(index.documents().size());
  bench.key("vocab");
  bench.u64(index.bm25().vocab());
  bench.key("avg_tokens");
  bench.num(index.bm25().avg_len());
  bench.end_object();
  bench.key("engine");
  bench.begin_object();
  bench.key("name");
  bench.str("disk-ivfpq");
  bench.key("repo");
  bench.str(index.engine_repo());
  bench.key("commit");
  bench.str(index.engine_commit());
  bench.key("tool");
  bench.str("ivfpq_topk");
  bench.key("tool_path");
  bench.str(index.tool_path());
  bench.key("dim");
  bench.u64(index.dim());
  bench.key("nlist");
  bench.u64(index.index_nlist());
  bench.key("m");
  bench.u64(index.index_m());
  bench.key("kpq");
  bench.u64(index.index_kpq());
  bench.key("ntotal");
  bench.u64(index.index_ntotal());
  bench.key("index_bytes");
  bench.u64(index.tool_index_bytes());
  bench.key("topk_k");
  bench.u64(index.tool_k());
  bench.key("nprobe");
  bench.u64(index.nprobe());
  bench.key("rows");
  bench.u64(index.tool_rows());
  bench.key("queries");
  bench.u64(index.queries().size());
  bench.key("min_rows_per_query");
  bench.u64(index.tool_rows_per_query_min());
  bench.key("short_queries");
  bench.u64(index.tool_short_queries());
  bench.key("scanned_vectors");
  bench.u64(index.tool_scanned_vectors());
  bench.key("total_ms");
  bench.num(tool_total_ms);
  bench.end_object();
  bench.key("methods");
  bench.begin_object();
  bench.key("bm25");
  bench.begin_object();
  bench.key("recall_at_k");
  bench.num(bm25_recall);
  bench.key("qps");
  bench.num(bm25_timing.qps);
  bench.key("p50_ms");
  bench.num(bm25_timing.p50_ms);
  bench.key("p99_ms");
  bench.num(bm25_timing.p99_ms);
  bench.key("mean_ms");
  bench.num(bm25_timing.mean_ms);
  bench.end_object();
  bench.key("vector");
  bench.begin_object();
  bench.key("recall_at_k");
  bench.num(vector_recall);
  bench.key("qps");
  bench.num(vector_qps);
  bench.key("mean_ms");
  bench.num(vector_mean_ms);
  bench.key("total_ms");
  bench.num(tool_total_ms);
  bench.key("note");
  bench.str("ivfpq_topk topk.total_ms over its query loop; no per-query percentiles");
  bench.end_object();
  bench.key("rrf");
  bench.begin_object();
  bench.key("recall_at_k");
  bench.num(rrf_recall);
  bench.key("qps");
  bench.num(search_timing.qps);
  bench.key("p50_ms");
  bench.num(search_timing.p50_ms);
  bench.key("p99_ms");
  bench.num(search_timing.p99_ms);
  bench.key("mean_ms");
  bench.num(search_timing.mean_ms);
  bench.key("note");
  bench.str("BM25 + RRF + exact re-rank timed together; recall of the fused order");
  bench.end_object();
  bench.key("rerank");
  bench.begin_object();
  bench.key("recall_at_k");
  bench.num(rerank_recall);
  bench.key("qps");
  bench.num(search_timing.qps);
  bench.key("p50_ms");
  bench.num(search_timing.p50_ms);
  bench.key("p99_ms");
  bench.num(search_timing.p99_ms);
  bench.key("mean_ms");
  bench.num(search_timing.mean_ms);
  bench.key("note");
  bench.str("same timed pass as rrf; recall of the re-ranked order");
  bench.end_object();
  bench.end_object();
  bench.key("traces");
  bench.begin_object();
  bench.key("dir");
  bench.str(args.traces);
  bench.key("files");
  bench.u64(queries);
  bench.end_object();
  bench.end_object();

  make_directory("bench");
  if (!write_file(args.bench_out, bench.text() + "\n", err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    return 2;
  }

  std::printf("bench.bm25.recall_at_%u=%.6f\n", args.k, bm25_recall);
  std::printf("bench.bm25.qps=%.1f\n", bm25_timing.qps);
  std::printf("bench.vector.recall_at_%u=%.6f\n", args.k, vector_recall);
  std::printf("bench.vector.qps=%.1f\n", vector_qps);
  std::printf("bench.rrf.recall_at_%u=%.6f\n", args.k, rrf_recall);
  std::printf("bench.rrf.qps=%.1f\n", search_timing.qps);
  std::printf("bench.rerank.recall_at_%u=%.6f\n", args.k, rerank_recall);
  std::printf("bench.traces=%llu\n", static_cast<unsigned long long>(queries));
  std::printf("bench.json=%s\n", args.bench_out.c_str());
  return 0;
}
