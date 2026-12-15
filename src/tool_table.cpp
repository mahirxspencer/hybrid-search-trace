#include "tool_table.h"

#include <cmath>
#include <cstdlib>
#include <string>

namespace hst {

const std::string* ToolTable::find(const char* key) const {
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

const std::string& ToolTable::value(const char* key) const {
  static const std::string empty;
  const std::string* found = find(key);
  return found == nullptr ? empty : *found;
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

bool parse_tool_table(const std::string& text, ToolTable* out, std::string* error) {
  out->keys.clear();
  out->map.clear();
  out->rows.clear();
  bool header = false;
  size_t start = 0;
  while (start < text.size()) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos) {
      end = text.size();
    }
    std::string line = text.substr(start, end - start);
    start = end + 1;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    if (!header) {
      if (line == kToolColumns) {
        header = true;
        continue;
      }
      const size_t equal = line.find('=');
      if (equal == std::string::npos || equal == 0) {
        *error = "expected key=value or the TSV column line, got '" + line + "'";
        return false;
      }
      const std::string key = line.substr(0, equal);
      const std::string value = line.substr(equal + 1);
      out->keys.emplace_back(key, value);
      out->map[key] = value;
      continue;
    }
    const std::vector<std::string> fields = split_tabs(line);
    uint64_t query = 0;
    uint64_t rank = 0;
    uint64_t doc = 0;
    ToolRow row;
    if (fields.size() != 5 || !parse_u64_text(fields[0], &query) ||
        !parse_u64_text(fields[1], &rank) || !parse_u64_text(fields[2], &doc) ||
        query > 0xFFFFFFFFull || rank > 0xFFFFFFFFull || doc > 0xFFFFFFFFull ||
        !parse_double_text(fields[3], &row.adc) ||
        !parse_double_text(fields[4], &row.exact)) {
      *error = "bad TSV row '" + line + "'";
      return false;
    }
    row.query = static_cast<uint32_t>(query);
    row.rank = static_cast<uint32_t>(rank);
    row.doc = static_cast<uint32_t>(doc);
    out->rows.push_back(row);
  }
  if (!header) {
    *error = "the table has no TSV column line";
    return false;
  }
  return true;
}

}  // namespace hst
