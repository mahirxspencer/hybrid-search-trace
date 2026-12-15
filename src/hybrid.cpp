#include "hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.h"

namespace hst {
namespace {

void set_error(char* err, size_t err_cap, const char* fmt, ...) {
  if (err == nullptr || err_cap == 0) {
    return;
  }
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(err, err_cap, fmt, args);
  va_end(args);
}

bool read_rows(const std::string& path,
               std::vector<std::pair<std::string, std::string>>* out, char* err,
               size_t err_cap) {
  out->clear();
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    set_error(err, err_cap, "cannot open %s", path.c_str());
    return false;
  }
  char* line = nullptr;
  size_t capacity = 0;
  ssize_t length = 0;
  uint32_t expected = 0;
  bool ok = true;
  while ((length = ::getline(&line, &capacity, file)) != -1) {
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
      line[--length] = '\0';
    }
    if (length == 0) {
      continue;
    }
    char* first = std::strchr(line, '\t');
    char* second = first == nullptr ? nullptr : std::strchr(first + 1, '\t');
    if (first == nullptr || second == nullptr) {
      set_error(err, err_cap, "%s: a row is not id<TAB>title<TAB>text", path.c_str());
      ok = false;
      break;
    }
    *first = '\0';
    *second = '\0';
    char* end = nullptr;
    const unsigned long id = std::strtoul(line, &end, 10);
    if (end == line || *end != '\0' || id != expected) {
      set_error(err, err_cap, "%s: row %u has id '%s'", path.c_str(), expected, line);
      ok = false;
      break;
    }
    out->emplace_back(std::string(first + 1), std::string(second + 1));
    ++expected;
  }
  std::free(line);
  std::fclose(file);
  if (!ok) {
    return false;
  }
  if (out->empty()) {
    set_error(err, err_cap, "%s has no rows", path.c_str());
    return false;
  }
  return true;
}

bool parse_u64_text(const std::string& text, uint64_t* out) noexcept {
  if (text.empty() || text[0] == '-') {
    return false;
  }
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    return false;
  }
  *out = static_cast<uint64_t>(value);
  return true;
}

bool parse_u32_text(const std::string& text, uint32_t* out) noexcept {
  uint64_t value = 0;
  if (!parse_u64_text(text, &value) || value > 0xFFFFFFFFull) {
    return false;
  }
  *out = static_cast<uint32_t>(value);
  return true;
}

bool parse_double_text(const std::string& text, double* out) noexcept {
  if (text.empty()) {
    return false;
  }
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
    return false;
  }
  *out = value;
  return true;
}

std::vector<std::string> split_tabs(const std::string& line) {
  std::vector<std::string> fields;
  size_t start = 0;
  for (;;) {
    const size_t tab = line.find('\t', start);
    if (tab == std::string::npos) {
      fields.push_back(line.substr(start));
      break;
    }
    fields.push_back(line.substr(start, tab - start));
    start = tab + 1;
  }
  return fields;
}

}  // namespace

HybridIndex::HybridIndex() = default;
HybridIndex::~HybridIndex() = default;

bool HybridIndex::load_documents(const std::string& path, char* err, size_t err_cap) {
  std::vector<std::pair<std::string, std::string>> rows;
  if (!read_rows(path, &rows, err, err_cap)) {
    return false;
  }
  documents_.clear();
  documents_.reserve(rows.size());
  for (auto& row : rows) {
    documents_.push_back(Document{std::move(row.first), std::move(row.second)});
  }
  return true;
}

bool HybridIndex::load_queries(const std::string& path, char* err, size_t err_cap) {
  std::vector<std::pair<std::string, std::string>> rows;
  if (!read_rows(path, &rows, err, err_cap)) {
    return false;
  }
  queries_.clear();
  queries_.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    Query query;
    query.id = static_cast<uint32_t>(i);
    query.title = std::move(rows[i].first);
    query.text = std::move(rows[i].second);
    queries_.push_back(std::move(query));
  }
  return true;
}

// Reads a 2-D C-order '<f4' .npy file (version 1.0 or 2.0). The embedder is
// the only writer, so the header check is exact and the payload is read as one
// block of float32.
bool HybridIndex::load_embeddings(const std::string& path, uint32_t expected_rows,
                                  std::vector<float>* out, char* err, size_t err_cap) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    set_error(err, err_cap, "cannot open %s", path.c_str());
    return false;
  }
  unsigned char prefix[12] = {};
  if (std::fread(prefix, 1, 10, file) != 10 || prefix[0] != 0x93 ||
      std::memcmp(prefix + 1, "NUMPY", 5) != 0) {
    std::fclose(file);
    set_error(err, err_cap, "%s is not a .npy file", path.c_str());
    return false;
  }
  const unsigned major = prefix[6];
  uint64_t header_len = 0;
  if (major == 1) {
    header_len = static_cast<uint64_t>(prefix[8]) | (static_cast<uint64_t>(prefix[9]) << 8);
  } else if (major == 2) {
    if (std::fread(prefix + 10, 1, 2, file) != 2) {
      std::fclose(file);
      set_error(err, err_cap, "%s: short .npy header", path.c_str());
      return false;
    }
    header_len = static_cast<uint64_t>(prefix[8]) | (static_cast<uint64_t>(prefix[9]) << 8) |
                 (static_cast<uint64_t>(prefix[10]) << 16) |
                 (static_cast<uint64_t>(prefix[11]) << 24);
  } else {
    std::fclose(file);
    set_error(err, err_cap, "%s: unsupported .npy version %u", path.c_str(), major);
    return false;
  }
  if (header_len == 0 || header_len > 4096) {
    std::fclose(file);
    set_error(err, err_cap, "%s: bad .npy header length", path.c_str());
    return false;
  }
  std::string header(static_cast<size_t>(header_len), '\0');
  if (std::fread(header.data(), 1, header.size(), file) != header.size()) {
    std::fclose(file);
    set_error(err, err_cap, "%s: short .npy header", path.c_str());
    return false;
  }
  if (header.find("'<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos) {
    std::fclose(file);
    set_error(err, err_cap, "%s: expected a C-order float32 array", path.c_str());
    return false;
  }
  const size_t shape = header.find("'shape':");
  unsigned long rows = 0;
  unsigned long cols = 0;
  if (shape == std::string::npos ||
      std::sscanf(header.c_str() + shape, "'shape': (%lu, %lu", &rows, &cols) != 2) {
    std::fclose(file);
    set_error(err, err_cap, "%s: cannot read the shape", path.c_str());
    return false;
  }
  if (rows != expected_rows || cols == 0 || cols > 4096) {
    std::fclose(file);
    set_error(err, err_cap, "%s has shape (%lu, %lu), expected (%u, dim)", path.c_str(),
              rows, cols, expected_rows);
    return false;
  }
  if (dim_ == 0) {
    dim_ = static_cast<uint32_t>(cols);
  } else if (cols != dim_) {
    std::fclose(file);
    set_error(err, err_cap, "%s has dim %lu, expected %u", path.c_str(), cols, dim_);
    return false;
  }
  const long payload_start = std::ftell(file);
  if (std::fseek(file, 0, SEEK_END) != 0) {
    std::fclose(file);
    set_error(err, err_cap, "%s: cannot seek", path.c_str());
    return false;
  }
  const long file_end = std::ftell(file);
  std::fseek(file, payload_start, SEEK_SET);
  if (payload_start < 0 || file_end < payload_start) {
    std::fclose(file);
    set_error(err, err_cap, "%s: cannot size the payload", path.c_str());
    return false;
  }
  const uint64_t bytes = static_cast<uint64_t>(file_end - payload_start);
  const uint64_t count = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  if (bytes != count * sizeof(float)) {
    std::fclose(file);
    set_error(err, err_cap, "%s has %llu payload bytes, expected %llu", path.c_str(),
              static_cast<unsigned long long>(bytes),
              static_cast<unsigned long long>(count * sizeof(float)));
    return false;
  }
  out->assign(static_cast<size_t>(count), 0.0f);
  if (std::fread(out->data(), sizeof(float), static_cast<size_t>(count), file) != count) {
    std::fclose(file);
    set_error(err, err_cap, "%s: short payload", path.c_str());
    return false;
  }
  std::fclose(file);
  return true;
}

const std::string& HybridIndex::tool_value(const char* key) const {
  const auto it = tool_map_.find(key);
  if (it != tool_map_.end()) {
    return it->second;
  }
  static const std::string empty;
  return empty;
}

// The saved output of scripts/vector_topk.py: `key=value` lines, the tool's
// column header, then its TSV rows exactly as ivfpq_topk printed them.
bool HybridIndex::load_vector_topk(const std::string& path, char* err, size_t err_cap) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    set_error(err, err_cap, "cannot open %s", path.c_str());
    return false;
  }
  vector_lists_.assign(queries_.size(), {});
  tool_keys_.clear();
  tool_map_.clear();
  bool header = false;
  bool ok = true;
  uint64_t counted_rows = 0;
  // Compared as printed doubles: casting to float first can round a printed
  // value up by a few ULPs and turn a printed tie into an apparent decrease.
  std::vector<double> last_adc(queries_.size(), -1.0);
  char* line = nullptr;
  size_t capacity = 0;
  ssize_t length = 0;
  while (ok && (length = ::getline(&line, &capacity, file)) != -1) {
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
      line[--length] = '\0';
    }
    if (length == 0) {
      continue;
    }
    const std::string text(line, static_cast<size_t>(length));
    if (!header) {
      if (text == "query\trank\tid\tadc_dist\texact_dist") {
        header = true;
        continue;
      }
      const size_t equal = text.find('=');
      if (equal == std::string::npos) {
        set_error(err, err_cap, "%s: expected key=value or the TSV header, got '%s'",
                  path.c_str(), text.c_str());
        ok = false;
        break;
      }
      const std::string key = text.substr(0, equal);
      const std::string value = text.substr(equal + 1);
      tool_keys_.emplace_back(key, value);
      tool_map_[key] = value;
      continue;
    }
    const std::vector<std::string> fields = split_tabs(text);
    uint32_t query = 0;
    uint32_t rank = 0;
    uint32_t doc = 0;
    double adc = 0.0;
    double exact = 0.0;
    if (fields.size() != 5 || !parse_u32_text(fields[0], &query) ||
        !parse_u32_text(fields[1], &rank) || !parse_u32_text(fields[2], &doc) ||
        !parse_double_text(fields[3], &adc) || !parse_double_text(fields[4], &exact)) {
      set_error(err, err_cap, "%s: bad TSV row '%s'", path.c_str(), text.c_str());
      ok = false;
      break;
    }
    if (query >= queries_.size()) {
      set_error(err, err_cap, "%s: query %u is outside 0..%zu", path.c_str(), query,
                queries_.size() - 1);
      ok = false;
      break;
    }
    if (doc >= documents_.size()) {
      set_error(err, err_cap, "%s: id %u is outside 0..%zu", path.c_str(), doc,
                documents_.size() - 1);
      ok = false;
      break;
    }
    std::vector<VectorHit>& list = vector_lists_[query];
    if (rank != list.size() + 1) {
      set_error(err, err_cap, "%s: query %u has rank %u where %zu was expected", path.c_str(),
                query, rank, list.size() + 1);
      ok = false;
      break;
    }
    if (last_adc[query] >= 0.0 && adc < last_adc[query]) {
      set_error(err, err_cap, "%s: query %u rows are not ordered by ADC distance", path.c_str(),
                query);
      ok = false;
      break;
    }
    last_adc[query] = adc;
    list.push_back(VectorHit{doc, rank, static_cast<float>(adc), static_cast<float>(exact)});
    ++counted_rows;
  }
  std::free(line);
  std::fclose(file);
  if (!ok) {
    return false;
  }
  if (!header) {
    set_error(err, err_cap, "%s has no TSV header", path.c_str());
    return false;
  }

  const auto require_u64 = [&](const char* key, uint64_t* out) -> bool {
    if (!parse_u64_text(tool_value(key), out)) {
      set_error(err, err_cap, "%s: missing or bad key %s", path.c_str(), key);
      return false;
    }
    return true;
  };
  uint64_t value = 0;
  if (!require_u64("topk.k", &value) || value == 0 || value > 100) {
    set_error(err, err_cap, "%s: topk.k must be in 1..100", path.c_str());
    return false;
  }
  tool_k_ = static_cast<uint32_t>(value);
  if (!require_u64("topk.nprobe", &value) || value == 0) {
    set_error(err, err_cap, "%s: topk.nprobe must be >= 1", path.c_str());
    return false;
  }
  nprobe_ = static_cast<uint32_t>(value);
  if (!require_u64("topk.rows", &tool_rows_) || tool_rows_ != counted_rows) {
    set_error(err, err_cap, "%s: topk.rows=%llu but the table holds %llu rows", path.c_str(),
              static_cast<unsigned long long>(tool_rows_),
              static_cast<unsigned long long>(counted_rows));
    return false;
  }
  if (!require_u64("topk.queries", &value) || value != queries_.size()) {
    set_error(err, err_cap, "%s: topk.queries=%llu but there are %zu queries", path.c_str(),
              static_cast<unsigned long long>(value), queries_.size());
    return false;
  }
  if (!require_u64("topk.min_rows_per_query", &value)) {
    return false;
  }
  min_rows_ = static_cast<uint32_t>(value);
  if (!require_u64("topk.short_queries", &short_queries_) ||
      !require_u64("topk.scanned_vectors", &scanned_vectors_)) {
    return false;
  }
  double total_ms = 0.0;
  if (!parse_double_text(tool_value("topk.total_ms"), &total_ms) || total_ms < 0.0) {
    set_error(err, err_cap, "%s: missing or bad key topk.total_ms", path.c_str());
    return false;
  }
  total_ms_ = total_ms;
  if (!require_u64("index.dim", &value) || value != dim_) {
    set_error(err, err_cap, "%s: index.dim does not match the embeddings (%u)", path.c_str(),
              dim_);
    return false;
  }
  if (!require_u64("index.nlist", &nlist_) || nlist_ == 0 ||
      !require_u64("index.m", &m_) || m_ == 0 ||
      !require_u64("index.kpq", &kpq_) || kpq_ == 0 ||
      !require_u64("index.ntotal", &ntotal_) || ntotal_ != documents_.size()) {
    set_error(err, err_cap, "%s: bad index keys for a %zu-document corpus", path.c_str(),
              documents_.size());
    return false;
  }
  if (!require_u64("index.bytes", &index_bytes_)) {
    return false;
  }
  engine_commit_ = tool_value("engine.commit");
  engine_repo_ = tool_value("engine.repo");
  tool_path_ = tool_value("tool.path");
  if (engine_commit_.empty() || engine_repo_.empty() || tool_path_.empty()) {
    set_error(err, err_cap, "%s: missing engine.commit, engine.repo or tool.path", path.c_str());
    return false;
  }
  return true;
}

// groundtruth.tsv: query<TAB>rank<TAB>id<TAB>exact_dist2, one row per retained
// id, written by scripts/prepare.py from the exact scan.
bool HybridIndex::load_ground_truth(const std::string& path, char* err, size_t err_cap) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    set_error(err, err_cap, "cannot open %s", path.c_str());
    return false;
  }
  ground_truth_.assign(queries_.size(), {});
  bool ok = true;
  char* line = nullptr;
  size_t capacity = 0;
  ssize_t length = 0;
  while (ok && (length = ::getline(&line, &capacity, file)) != -1) {
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
      line[--length] = '\0';
    }
    if (length == 0) {
      continue;
    }
    const std::vector<std::string> fields = split_tabs(std::string(line));
    uint32_t query = 0;
    uint32_t rank = 0;
    uint32_t doc = 0;
    double dist = 0.0;
    if (fields.size() != 4 || !parse_u32_text(fields[0], &query) ||
        !parse_u32_text(fields[1], &rank) || !parse_u32_text(fields[2], &doc) ||
        !parse_double_text(fields[3], &dist)) {
      set_error(err, err_cap, "%s: bad row '%s'", path.c_str(), line);
      ok = false;
      break;
    }
    if (query >= queries_.size() || doc >= documents_.size()) {
      set_error(err, err_cap, "%s: query %u or id %u is out of range", path.c_str(), query, doc);
      ok = false;
      break;
    }
    std::vector<uint32_t>& truth = ground_truth_[query];
    if (rank != truth.size() + 1) {
      set_error(err, err_cap, "%s: query %u has rank %u where %zu was expected", path.c_str(),
                query, rank, truth.size() + 1);
      ok = false;
      break;
    }
    truth.push_back(doc);
  }
  std::free(line);
  std::fclose(file);
  if (!ok) {
    return false;
  }
  for (size_t query = 0; query < ground_truth_.size(); ++query) {
    if (ground_truth_[query].empty()) {
      set_error(err, err_cap, "%s has no rows for query %zu", path.c_str(), query);
      return false;
    }
  }
  return true;
}

bool HybridIndex::open(const std::string& docs_path, const std::string& queries_path,
                       const std::string& embeddings_path,
                       const std::string& query_embeddings_path,
                       const std::string& vector_topk_path,
                       const std::string& groundtruth_path, char* err, size_t err_cap) {
  if (!load_documents(docs_path, err, err_cap) || !load_queries(queries_path, err, err_cap)) {
    return false;
  }
  if (!bm25_.build(documents_, err, err_cap)) {
    return false;
  }
  if (!load_embeddings(embeddings_path, static_cast<uint32_t>(documents_.size()), &vectors_, err,
                       err_cap)) {
    return false;
  }
  if (!load_embeddings(query_embeddings_path, static_cast<uint32_t>(queries_.size()),
                       &query_vectors_, err, err_cap)) {
    return false;
  }
  if (!load_vector_topk(vector_topk_path, err, err_cap)) {
    return false;
  }
  if (!load_ground_truth(groundtruth_path, err, err_cap)) {
    return false;
  }
  return true;
}

bool HybridIndex::make_worker(Worker* worker, char* err, size_t err_cap) const {
  if (worker == nullptr) {
    set_error(err, err_cap, "worker is null");
    return false;
  }
  worker->scratch.scores.assign(documents_.size(), 0.0);
  worker->scratch.touched.reserve(1024);
  return true;
}

bool HybridIndex::search_bm25(uint32_t query_id, const Config& config, Worker* worker,
                              std::vector<std::string>* terms, std::vector<Bm25Hit>* out,
                              char* err, size_t err_cap) const {
  if (query_id >= queries_.size()) {
    set_error(err, err_cap, "query %u is outside 0..%zu", query_id, queries_.size() - 1);
    return false;
  }
  terms->clear();
  tokenize(queries_[query_id].text, terms);
  bm25_.search(*terms, config.depth, config.bm25, &worker->scratch, out);
  return true;
}

float HybridIndex::exact_distance(uint32_t doc, const float* query) const noexcept {
  const float* vector = &vectors_[static_cast<size_t>(doc) * dim_];
  float acc = 0.0f;
  for (uint32_t d = 0; d < dim_; ++d) {
    const float diff = vector[d] - query[d];
    acc += diff * diff;
  }
  return acc;
}

bool HybridIndex::search(uint32_t query_id, const Config& config, Worker* worker, Result* out,
                         char* err, size_t err_cap) {
  if (query_id >= queries_.size()) {
    set_error(err, err_cap, "query %u is outside 0..%zu", query_id, queries_.size() - 1);
    return false;
  }
  if (config.depth == 0 || config.depth > tool_k_) {
    set_error(err, err_cap, "depth %u is not in 1..%u (the engine tool's top-k)", config.depth,
              tool_k_);
    return false;
  }
  Result result;
  if (!search_bm25(query_id, config, worker, &result.query_terms, &result.bm25, err, err_cap)) {
    return false;
  }

  // The vector list is the engine tool's output for this query, capped at the
  // configured depth. Its rank is the tool's rank.
  const std::vector<VectorHit>& tool_rows = vector_lists_[query_id];
  const size_t vector_count = std::min<size_t>(config.depth, tool_rows.size());
  result.vector.assign(tool_rows.begin(),
                       tool_rows.begin() + static_cast<std::ptrdiff_t>(vector_count));
  fuse_and_rerank(&result, &query_vectors_[static_cast<size_t>(query_id) * dim_],
                  ground_truth_[query_id], config);
  *out = std::move(result);
  return true;
}

bool HybridIndex::search_live(const LiveQuery& live, const Config& config, Worker* worker,
                              Result* out, char* err, size_t err_cap) const {
  if (config.depth == 0 || config.depth > tool_k_) {
    set_error(err, err_cap, "depth %u is not in 1..%u (the engine tool's top-k)", config.depth,
              tool_k_);
    return false;
  }
  if (live.embedding.size() != dim_) {
    set_error(err, err_cap, "live embedding has %zu values, expected %u", live.embedding.size(),
              dim_);
    return false;
  }
  if (live.vector.topk_k != tool_k_ || live.vector.rows != live.vector.hits.size()) {
    set_error(err, err_cap, "the live tool rows do not match this index");
    return false;
  }
  for (const VectorHit& hit : live.vector.hits) {
    if (hit.doc >= documents_.size()) {
      set_error(err, err_cap, "live tool id %u is outside the corpus", hit.doc);
      return false;
    }
  }
  Result result;
  tokenize(live.text, &result.query_terms);
  bm25_.search(result.query_terms, config.depth, config.bm25, &worker->scratch, &result.bm25);
  const size_t vector_count = std::min<size_t>(config.depth, live.vector.hits.size());
  result.vector.assign(live.vector.hits.begin(),
                       live.vector.hits.begin() + static_cast<std::ptrdiff_t>(vector_count));
  fuse_and_rerank(&result, live.embedding.data(), live.ground_truth, config);
  *out = std::move(result);
  return true;
}

bool HybridIndex::exact_topk_live(const std::vector<float>& embedding, uint32_t k,
                                  std::vector<uint32_t>* out, char* err,
                                  size_t err_cap) const {
  if (embedding.size() != dim_) {
    set_error(err, err_cap, "embedding has %zu values, expected %u", embedding.size(), dim_);
    return false;
  }
  if (k == 0 || k > documents_.size()) {
    set_error(err, err_cap, "k %u is not in 1..%zu", k, documents_.size());
    return false;
  }
  // Sorted (distance, doc) pairs of at most k entries: a document that loses
  // to the k-th entry costs one comparison, and ties keep the smaller id.
  std::vector<std::pair<float, uint32_t>> best;
  best.reserve(k + 1);
  for (uint32_t doc = 0; doc < documents_.size(); ++doc) {
    const float distance = exact_distance(doc, embedding.data());
    if (best.size() == k) {
      const std::pair<float, uint32_t>& last = best.back();
      if (distance > last.first || (distance == last.first && doc > last.second)) {
        continue;
      }
    }
    size_t at = 0;
    while (at < best.size() && (best[at].first < distance ||
                                (best[at].first == distance && best[at].second < doc))) {
      ++at;
    }
    best.insert(best.begin() + static_cast<std::ptrdiff_t>(at), {distance, doc});
    if (best.size() > k) {
      best.pop_back();
    }
  }
  out->clear();
  out->reserve(best.size());
  for (const auto& entry : best) {
    out->push_back(entry.second);
  }
  return true;
}

void HybridIndex::fuse_and_rerank(Result* result, const float* query,
                                  const std::vector<uint32_t>& truth,
                                  const Config& config) const {
  Result& res = *result;
  // RRF over the two lists. A document in both lists gets both terms; the
  // map only collects, the sort below is a strict total order on (score, doc).
  std::unordered_map<uint32_t, size_t> position;
  position.reserve(res.bm25.size() + res.vector.size());
  std::vector<FusedHit> fused;
  fused.reserve(res.bm25.size() + res.vector.size());
  const auto entry = [&](uint32_t doc) -> FusedHit& {
    const auto found = position.find(doc);
    if (found != position.end()) {
      return fused[found->second];
    }
    position.emplace(doc, fused.size());
    fused.emplace_back();
    fused.back().doc = doc;
    return fused.back();
  };
  for (size_t i = 0; i < res.bm25.size(); ++i) {
    FusedHit& hit = entry(res.bm25[i].doc);
    hit.bm25_rank = static_cast<int>(i + 1);
    hit.bm25_score = res.bm25[i].score;
    hit.bm25_term = 1.0 / (config.rrf_k + static_cast<double>(i + 1));
    hit.score += hit.bm25_term;
  }
  for (size_t i = 0; i < res.vector.size(); ++i) {
    FusedHit& hit = entry(res.vector[i].doc);
    hit.vector_rank = static_cast<int>(i + 1);
    hit.adc = res.vector[i].adc;
    hit.vector_term = 1.0 / (config.rrf_k + static_cast<double>(i + 1));
    hit.score += hit.vector_term;
  }
  std::sort(fused.begin(), fused.end(), [](const FusedHit& a, const FusedHit& b) {
    if (a.score != b.score) {
      return a.score > b.score;
    }
    return a.doc < b.doc;
  });

  // Exact distances for every fused document. For a vector candidate the
  // value agrees with the tool's exact_dist column; the trace's fused rows
  // carry this recomputation, and `make check` pins it to numpy.
  for (FusedHit& hit : fused) {
    hit.exact = exact_distance(hit.doc, query);
    for (size_t i = 0; i < truth.size(); ++i) {
      if (truth[i] == hit.doc) {
        hit.gt_rank = static_cast<int>(i + 1);
        break;
      }
    }
  }

  // Exact re-rank of the fused list: (exact distance asc, doc asc).
  std::vector<uint32_t> reranked(fused.size());
  std::iota(reranked.begin(), reranked.end(), 0u);
  std::sort(reranked.begin(), reranked.end(), [&fused](uint32_t a, uint32_t b) {
    if (fused[a].exact != fused[b].exact) {
      return fused[a].exact < fused[b].exact;
    }
    return fused[a].doc < fused[b].doc;
  });
  res.fused = std::move(fused);
  res.reranked = std::move(reranked);
}

std::string HybridIndex::trace_json(uint32_t query_id, const Config& config,
                                    const Result& result) const {
  TraceView view;
  view.live = false;
  view.query = &queries_[query_id];
  view.query_vector = &query_vectors_[static_cast<size_t>(query_id) * dim_];
  view.ground_truth = &ground_truth_[query_id];
  view.topk_k = tool_k_;
  view.nprobe = nprobe_;
  view.rows = tool_rows_;
  view.queries = queries_.size();
  view.min_rows = min_rows_;
  view.short_queries = short_queries_;
  view.scanned = scanned_vectors_;
  view.total_ms = total_ms_;
  return trace_body(view, config, result);
}

std::string HybridIndex::trace_json_live(const LiveQuery& live, const Config& config,
                                         const Result& result) const {
  TraceView view;
  view.live = true;
  view.text = &live.text;
  view.query_vector = live.embedding.data();
  view.ground_truth = &live.ground_truth;
  view.topk_k = live.vector.topk_k;
  view.nprobe = live.vector.nprobe;
  view.rows = live.vector.rows;
  view.queries = 1;
  view.min_rows = live.vector.min_rows_per_query;
  view.short_queries = live.vector.short_queries;
  view.scanned = live.vector.scanned_vectors;
  view.total_ms = live.vector.total_ms;
  return trace_body(view, config, result);
}

std::string HybridIndex::trace_body(const TraceView& view, const Config& config,
                                    const Result& result) const {
  const float* query_vector = view.query_vector;
  Json json;
  json.begin_object();
  json.key("format");
  json.str("hybrid-search-trace/1");

  json.key("query");
  json.begin_object();
  json.key("id");
  if (view.live) {
    json.null();
  } else {
    json.u64(view.query->id);
  }
  if (view.live) {
    json.key("live");
    json.boolean(true);
  }
  json.key("title");
  json.str(view.live ? "Live query" : view.query->title);
  json.key("text");
  json.str(view.live ? *view.text : view.query->text);
  json.key("terms");
  json.begin_array();
  for (const std::string& term : result.query_terms) {
    json.str(term);
  }
  json.end_array();
  json.end_object();

  json.key("params");
  json.begin_object();
  json.key("k");
  json.u64(config.k);
  json.key("depth");
  json.u64(config.depth);
  json.key("nprobe");
  json.u64(nprobe_);
  json.key("rrf_k");
  json.num(config.rrf_k);
  json.key("bm25_k1");
  json.num(config.bm25.k1);
  json.key("bm25_b");
  json.num(config.bm25.b);
  json.end_object();

  json.key("corpus");
  json.begin_object();
  json.key("docs");
  json.u64(documents_.size());
  json.key("vocab");
  json.u64(bm25_.vocab());
  json.key("avg_tokens");
  json.num(bm25_.avg_len());
  json.end_object();

  json.key("engine");
  json.begin_object();
  json.key("name");
  json.str("disk-ivfpq");
  json.key("repo");
  json.str(engine_repo_);
  json.key("commit");
  json.str(engine_commit_);
  json.key("tool");
  json.str("ivfpq_topk");
  json.key("tool_path");
  json.str(tool_path_);
  json.key("dim");
  json.u64(dim_);
  json.key("nlist");
  json.u64(nlist_);
  json.key("m");
  json.u64(m_);
  json.key("kpq");
  json.u64(kpq_);
  json.key("ntotal");
  json.u64(ntotal_);
  json.key("index_bytes");
  json.u64(index_bytes_);
  json.key("topk_k");
  json.u64(view.topk_k);
  json.key("nprobe");
  json.u64(view.nprobe);
  json.key("rows");
  json.u64(view.rows);
  json.key("queries");
  json.u64(view.queries);
  json.key("min_rows_per_query");
  json.u64(view.min_rows);
  json.key("short_queries");
  json.u64(view.short_queries);
  json.key("scanned_vectors");
  json.u64(view.scanned);
  json.key("total_ms");
  json.num(view.total_ms);
  json.end_object();

  json.key("ground_truth");
  json.begin_array();
  for (uint32_t doc : *view.ground_truth) {
    json.u64(doc);
  }
  json.end_array();

  json.key("bm25");
  json.begin_object();
  json.key("hits");
  json.begin_array();
  for (size_t i = 0; i < result.bm25.size(); ++i) {
    const Bm25Hit& hit = result.bm25[i];
    json.begin_object();
    json.key("rank");
    json.u64(i + 1);
    json.key("doc");
    json.u64(hit.doc);
    json.key("title");
    json.str(documents_[hit.doc].title);
    json.key("score");
    json.num(hit.score);
    json.key("exact");
    json.num(exact_distance(hit.doc, query_vector));
    json.key("terms");
    json.begin_array();
    for (const TermContribution& part : bm25_.explain(result.query_terms, hit.doc, config.bm25)) {
      json.begin_object();
      json.key("term");
      json.str(part.term);
      json.key("tf");
      json.u64(part.tf);
      json.key("df");
      json.u64(part.df);
      json.key("idf");
      json.num(part.idf);
      json.key("contribution");
      json.num(part.contribution);
      json.end_object();
    }
    json.end_array();
    json.end_object();
  }
  json.end_array();
  json.end_object();

  json.key("vector");
  json.begin_object();
  json.key("hits");
  json.begin_array();
  for (size_t i = 0; i < result.vector.size(); ++i) {
    const VectorHit& hit = result.vector[i];
    json.begin_object();
    json.key("rank");
    json.u64(hit.rank);
    json.key("doc");
    json.u64(hit.doc);
    json.key("title");
    json.str(documents_[hit.doc].title);
    json.key("adc");
    json.num(hit.adc);
    json.key("exact");
    json.num(hit.exact);
    json.end_object();
  }
  json.end_array();
  json.end_object();

  json.key("rrf");
  json.begin_object();
  json.key("k");
  json.num(config.rrf_k);
  json.key("hits");
  json.begin_array();
  for (size_t i = 0; i < result.fused.size(); ++i) {
    const FusedHit& hit = result.fused[i];
    json.begin_object();
    json.key("rank");
    json.u64(i + 1);
    json.key("doc");
    json.u64(hit.doc);
    json.key("title");
    json.str(documents_[hit.doc].title);
    json.key("score");
    json.num(hit.score);
    json.key("bm25");
    if (hit.bm25_rank == 0) {
      json.null();
    } else {
      json.begin_object();
      json.key("rank");
      json.u64(static_cast<uint64_t>(hit.bm25_rank));
      json.key("score");
      json.num(hit.bm25_score);
      json.key("term");
      json.num(hit.bm25_term);
      json.end_object();
    }
    json.key("vector");
    if (hit.vector_rank == 0) {
      json.null();
    } else {
      json.begin_object();
      json.key("rank");
      json.u64(static_cast<uint64_t>(hit.vector_rank));
      json.key("adc");
      json.num(hit.adc);
      json.key("term");
      json.num(hit.vector_term);
      json.end_object();
    }
    json.key("exact");
    json.num(hit.exact);
    json.key("gt_rank");
    json.u64(static_cast<uint64_t>(hit.gt_rank));
    json.end_object();
  }
  json.end_array();
  json.end_object();

  json.key("rerank");
  json.begin_object();
  json.key("hits");
  json.begin_array();
  for (size_t i = 0; i < result.reranked.size(); ++i) {
    const uint32_t index = result.reranked[i];
    const FusedHit& hit = result.fused[index];
    json.begin_object();
    json.key("rank");
    json.u64(i + 1);
    json.key("doc");
    json.u64(hit.doc);
    json.key("title");
    json.str(documents_[hit.doc].title);
    json.key("exact");
    json.num(hit.exact);
    json.key("gt_rank");
    json.u64(static_cast<uint64_t>(hit.gt_rank));
    json.key("rrf_rank");
    json.u64(static_cast<uint64_t>(index + 1));
    json.key("rrf_score");
    json.num(hit.score);
    json.key("bm25");
    if (hit.bm25_rank == 0) {
      json.null();
    } else {
      json.begin_object();
      json.key("rank");
      json.u64(static_cast<uint64_t>(hit.bm25_rank));
      json.key("term");
      json.num(hit.bm25_term);
      json.end_object();
    }
    json.key("vector");
    if (hit.vector_rank == 0) {
      json.null();
    } else {
      json.begin_object();
      json.key("rank");
      json.u64(static_cast<uint64_t>(hit.vector_rank));
      json.key("term");
      json.num(hit.vector_term);
      json.end_object();
    }
    json.end_object();
  }
  json.end_array();
  json.end_object();

  json.key("final");
  json.begin_array();
  const size_t final_count = std::min<size_t>(config.k, result.reranked.size());
  for (size_t i = 0; i < final_count; ++i) {
    json.u64(result.fused[result.reranked[i]].doc);
  }
  json.end_array();

  json.end_object();
  return json.text();
}

}  // namespace hst
