// Parsing for the text table printed by disk-ivfpq's `ivfpq_topk` tool (and
// saved by scripts/vector_topk.py): `key=value` lines, the tool's column line,
// then TSV rows `query rank id adc_dist exact_dist`. Both the saved table
// (HybridIndex::load_vector_topk) and a live helper reply (parse_live_table)
// are read through this one parser.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hst {

inline constexpr const char* kToolColumns = "query\trank\tid\tadc_dist\texact_dist";

// One TSV row of the tool's table.
struct ToolRow {
  uint32_t query = 0;
  uint32_t rank = 0;  // 1-based rank from ivfpq_topk
  uint32_t doc = 0;
  double adc = 0.0;
  double exact = 0.0;
};

// One parsed tool output: the key block as printed (in order, for the trace)
// and the rows as printed, with the fields converted to numbers.
struct ToolTable {
  std::vector<std::pair<std::string, std::string>> keys;
  std::unordered_map<std::string, std::string> map;
  std::vector<ToolRow> rows;

  // The value of a key, or null when the key is absent.
  const std::string* find(const char* key) const;
  // The value of a key, or an empty string when the key is absent.
  const std::string& value(const char* key) const;
};

bool parse_u64_text(const std::string& text, uint64_t* out) noexcept;
bool parse_u32_text(const std::string& text, uint32_t* out) noexcept;
bool parse_double_text(const std::string& text, double* out) noexcept;
std::vector<std::string> split_tabs(const std::string& line);

// Parses a whole tool output. Every non-empty line before the column line must
// be `key=value`; after it every non-empty line must be a 5-field TSV row
// whose query, rank and id are unsigned 32-bit integers and whose two
// distances are finite numbers. Semantic checks (ranges, ordering, counts)
// stay with the caller. `error` gets a short reason on failure.
bool parse_tool_table(const std::string& text, ToolTable* out, std::string* error);

}  // namespace hst
