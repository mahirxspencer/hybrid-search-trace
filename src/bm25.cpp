#include "bm25.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <utility>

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

// Function words only: stripping content words would move the metric, not
// clean it. The list is duplicated verbatim in scripts/check.py, which
// recomputes BM25 independently; a drift there fails `make check`.
constexpr const char* kStopwords[] = {
    "a",     "an",    "and",   "are",   "as",    "at",    "be",    "been",
    "but",   "by",    "for",   "from",  "had",   "has",   "have",  "he",
    "her",   "his",   "i",     "if",    "in",    "into",  "is",    "it",
    "its",   "of",    "on",    "or",    "our",   "she",   "so",    "that",
    "the",   "their", "them",  "then",  "there", "these", "they",  "this",
    "to",    "was",   "we",    "were",  "what",  "when",  "where", "which",
    "who",   "will",  "with",  "you",   "your",
};
constexpr size_t kStopwordCount = sizeof(kStopwords) / sizeof(kStopwords[0]);

// The one ordering: higher score first, smaller document id on a tie.
bool better(const Bm25Hit& a, const Bm25Hit& b) noexcept {
  return a.score > b.score || (a.score == b.score && a.doc < b.doc);
}

}  // namespace

bool is_stopword(const std::string& token) {
  for (size_t i = 0; i < kStopwordCount; ++i) {
    if (token == kStopwords[i]) {
      return true;
    }
  }
  return false;
}

void tokenize(const std::string& text, std::vector<std::string>* out) {
  out->clear();
  std::string current;
  const auto flush = [&]() {
    if (current.size() >= 2 && !is_stopword(current)) {
      out->push_back(current);
    }
    current.clear();
  };
  for (const char raw : text) {
    const unsigned char c = static_cast<unsigned char>(raw);
    if (c >= 'a' && c <= 'z') {
      current.push_back(static_cast<char>(c));
    } else if (c >= 'A' && c <= 'Z') {
      current.push_back(static_cast<char>(c - 'A' + 'a'));
    } else if (c >= '0' && c <= '9') {
      current.push_back(static_cast<char>(c));
    } else {
      flush();
    }
  }
  flush();
}

double Bm25Index::idf_of(uint32_t df, uint64_t docs) noexcept {
  return std::log(1.0 + (static_cast<double>(docs) - df + 0.5) /
                            (static_cast<double>(df) + 0.5));
}

const Bm25Index::Term* Bm25Index::find(const std::string& term) const noexcept {
  const auto it = dict_.find(term);
  if (it == dict_.end()) {
    return nullptr;
  }
  return &terms_[it->second];
}

uint32_t Bm25Index::tf_of(const Term& term, uint32_t doc) const noexcept {
  // Postings are appended in ascending doc order, so one binary search lands
  // on the document or on the gap after it.
  const auto it = std::lower_bound(
      term.postings.begin(), term.postings.end(), doc,
      [](const Posting& posting, uint32_t wanted) { return posting.doc < wanted; });
  if (it == term.postings.end() || it->doc != doc) {
    return 0;
  }
  return it->tf;
}

bool Bm25Index::build(const std::vector<Document>& docs, char* err, size_t err_cap) {
  lengths_.clear();
  lengths_.reserve(docs.size());
  dict_.clear();
  dict_.reserve(1 << 16);
  terms_.clear();
  terms_.reserve(1 << 16);
  total_tokens_ = 0;

  std::vector<std::string> tokens;
  for (size_t row = 0; row < docs.size(); ++row) {
    tokens.clear();
    tokens.reserve(64);
    tokenize(docs[row].title + " " + docs[row].text, &tokens);
    lengths_.push_back(static_cast<uint32_t>(tokens.size()));
    total_tokens_ += tokens.size();
    // Sorting turns repeated terms into runs, so a term gets one posting per
    // document with its true tf, and the postings stay in doc order.
    std::sort(tokens.begin(), tokens.end());
    size_t start = 0;
    while (start < tokens.size()) {
      size_t end = start + 1;
      while (end < tokens.size() && tokens[end] == tokens[start]) {
        ++end;
      }
      const uint32_t tf = static_cast<uint32_t>(end - start);
      auto inserted = dict_.emplace(tokens[start], static_cast<uint32_t>(terms_.size()));
      if (inserted.second) {
        terms_.push_back(Term{});
      }
      Term& term = terms_[inserted.first->second];
      term.postings.push_back(Posting{static_cast<uint32_t>(row), tf});
      ++term.df;
      start = end;
    }
  }
  if (docs.empty()) {
    set_error(err, err_cap, "the corpus is empty");
    return false;
  }
  for (const Term& term : terms_) {
    if (term.df == 0 || term.postings.empty()) {
      set_error(err, err_cap, "a term has an empty posting list");
      return false;
    }
  }
  avg_len_ = static_cast<double>(total_tokens_) / static_cast<double>(docs.size());
  return true;
}

void Bm25Index::search(const std::vector<std::string>& query_terms, uint32_t depth,
                       const Bm25Config& config, Bm25Scratch* scratch,
                       std::vector<Bm25Hit>* out) const {
  out->clear();
  if (depth == 0 || lengths_.empty()) {
    return;
  }
  const uint64_t docs = lengths_.size();
  if (scratch->scores.size() != docs) {
    scratch->scores.assign(static_cast<size_t>(docs), 0.0);
    scratch->touched.clear();
  }
  scratch->touched.clear();

  // Each distinct query term contributes once: a word repeated in the query
  // is one information need, not two. The trace lists the tokenized query as
  // it is, so the reader can see the repetition the score ignores.
  std::vector<std::string> unique_terms;
  unique_terms.reserve(query_terms.size());
  for (const std::string& term : query_terms) {
    if (std::find(unique_terms.begin(), unique_terms.end(), term) == unique_terms.end()) {
      unique_terms.push_back(term);
    }
  }

  const double k1 = config.k1;
  const double b = config.b;
  for (const std::string& term_text : unique_terms) {
    const Term* term = find(term_text);
    if (term == nullptr) {
      continue;
    }
    const double idf = idf_of(term->df, docs);
    for (const Posting& posting : term->postings) {
      const double dl = static_cast<double>(lengths_[posting.doc]);
      const double norm = 1.0 - b + b * dl / (avg_len_ > 0.0 ? avg_len_ : 1.0);
      const double gain = idf * (posting.tf * (k1 + 1.0)) /
                          (static_cast<double>(posting.tf) + k1 * norm);
      if (scratch->scores[posting.doc] == 0.0) {
        scratch->touched.push_back(posting.doc);
      }
      scratch->scores[posting.doc] += gain;
    }
  }

  // A bounded heap whose root is the weakest retained entry. `better` is the
  // comparator, so the heap's "largest" element is the worst score: the root
  // is exactly the entry a new candidate must beat.
  std::vector<Bm25Hit> heap;
  heap.reserve(depth);
  for (const uint32_t doc : scratch->touched) {
    const Bm25Hit hit{doc, scratch->scores[doc]};
    if (heap.size() < depth) {
      heap.push_back(hit);
      std::push_heap(heap.begin(), heap.end(), better);
    } else if (better(hit, heap.front())) {
      std::pop_heap(heap.begin(), heap.end(), better);
      heap.back() = hit;
      std::push_heap(heap.begin(), heap.end(), better);
    }
  }
  std::sort(heap.begin(), heap.end(), better);
  *out = std::move(heap);
  for (const uint32_t doc : scratch->touched) {
    scratch->scores[doc] = 0.0;
  }
  scratch->touched.clear();
}

std::vector<TermContribution> Bm25Index::explain(
    const std::vector<std::string>& query_terms, uint32_t doc,
    const Bm25Config& config) const {
  std::vector<TermContribution> parts;
  if (doc >= lengths_.size()) {
    return parts;
  }
  const double k1 = config.k1;
  const double b = config.b;
  const double dl = static_cast<double>(lengths_[doc]);
  const double norm = 1.0 - b + b * dl / (avg_len_ > 0.0 ? avg_len_ : 1.0);
  std::vector<std::string> unique_terms;
  unique_terms.reserve(query_terms.size());
  for (const std::string& term : query_terms) {
    if (std::find(unique_terms.begin(), unique_terms.end(), term) == unique_terms.end()) {
      unique_terms.push_back(term);
    }
  }
  for (const std::string& term_text : unique_terms) {
    const Term* term = find(term_text);
    if (term == nullptr) {
      continue;
    }
    const uint32_t tf = tf_of(*term, doc);
    if (tf == 0) {
      continue;
    }
    const double idf = idf_of(term->df, lengths_.size());
    TermContribution part;
    part.term = term_text;
    part.tf = tf;
    part.df = term->df;
    part.idf = idf;
    part.contribution = idf * (tf * (k1 + 1.0)) / (static_cast<double>(tf) + k1 * norm);
    parts.push_back(std::move(part));
  }
  std::sort(parts.begin(), parts.end(),
            [](const TermContribution& a, const TermContribution& b) {
              if (a.contribution != b.contribution) {
                return a.contribution > b.contribution;
              }
              return a.term < b.term;
            });
  return parts;
}

}  // namespace hst
