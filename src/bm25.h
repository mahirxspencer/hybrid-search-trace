// A single-field BM25 index, written here rather than imported.
//
// The index is built once from the document set and is read-only afterwards,
// so N worker threads can search it concurrently:
//
//   - an inverted index: term -> ascending (doc, tf) postings,
//   - per-document retained-token counts, for the length normalisation,
//   - one score array per worker (`Bm25Scratch`), cleared at the end of each
//     query from the list of documents that query touched.
//
// The tokenizer is one rule, mirrored by scripts/check.py: lowercase ASCII,
// maximal runs of [a-z0-9], length >= 2, stopwords dropped. A document is
// `title + " " + text`; both sides of the trace then describe the same text.
//
// The BM25 form is the usual one, with each distinct query term contributing
// once (repeated query terms are not weighted again):
//
//   idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
//   score(d) = sum_t idf(t) * tf(t,d) * (k1 + 1)
//                         / (tf(t,d) + k1 * (1 - b + b * dl(d) / avgdl))
//
// Ties keep the smaller document id first. A bounded heap of `depth` entries
// avoids sorting the whole touched set.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hst {

struct Document {
  std::string title;
  std::string text;
};

struct Bm25Config {
  double k1 = 1.2;
  double b = 0.75;
};

struct Bm25Hit {
  uint32_t doc = 0;
  double score = 0.0;
};

// One term's share of one document's score, for the trace.
struct TermContribution {
  std::string term;
  uint32_t tf = 0;
  uint32_t df = 0;
  double idf = 0.0;
  double contribution = 0.0;
};

// Per-worker search state. `scores` is sized to the corpus once; `touched`
// lists the documents a query wrote, so clearing is O(matches) and not O(N).
struct Bm25Scratch {
  std::vector<double> scores;
  std::vector<uint32_t> touched;
};

bool is_stopword(const std::string& token);
void tokenize(const std::string& text, std::vector<std::string>* out);

class Bm25Index {
 public:
  // Builds the postings. Fails only on a corpus that does not fit the shape
  // (no documents, or a document id that is not its row).
  bool build(const std::vector<Document>& docs, char* err, size_t err_cap);

  // Fills `out` with at most `depth` hits, ordered by (score desc, doc asc).
  // `query_terms` is a tokenized query; duplicates are scored once.
  void search(const std::vector<std::string>& query_terms, uint32_t depth,
              const Bm25Config& config, Bm25Scratch* scratch,
              std::vector<Bm25Hit>* out) const;

  // The per-term contributions for one document, largest first. Used for the
  // fused top-k only, where the trace answers "why this document".
  std::vector<TermContribution> explain(const std::vector<std::string>& query_terms,
                                        uint32_t doc, const Bm25Config& config) const;

  uint64_t docs() const noexcept { return lengths_.size(); }
  uint64_t vocab() const noexcept { return terms_.size(); }
  uint64_t total_tokens() const noexcept { return total_tokens_; }
  double avg_len() const noexcept { return avg_len_; }

 private:
  struct Posting {
    uint32_t doc = 0;
    uint32_t tf = 0;
  };
  struct Term {
    uint32_t df = 0;
    std::vector<Posting> postings;
  };

  const Term* find(const std::string& term) const noexcept;
  static double idf_of(uint32_t df, uint64_t docs) noexcept;
  uint32_t tf_of(const Term& term, uint32_t doc) const noexcept;

  std::vector<Term> terms_;
  std::unordered_map<std::string, uint32_t> dict_;
  std::vector<uint32_t> lengths_;
  uint64_t total_tokens_ = 0;
  double avg_len_ = 0.0;
};

}  // namespace hst
