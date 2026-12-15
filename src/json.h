// A small JSON writer: objects, arrays, strings, numbers, booleans and null.
//
// The trace is the only JSON this project produces, and it is produced by one
// function, so a full parser or a library would be more surface than value.
// The writer keeps one "first element" flag per open container, which is what
// makes commas correct without the caller tracking them. Strings are escaped
// byte by byte; UTF-8 passes through unchanged, which JSON allows.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace hst {

class Json {
 public:
  void begin_object() {
    prefix();
    out_ += '{';
    stack_.push_back(true);
    after_key_ = false;
  }
  void end_object() {
    out_ += '}';
    stack_.pop_back();
    after_key_ = false;
  }
  void begin_array() {
    prefix();
    out_ += '[';
    stack_.push_back(true);
    after_key_ = false;
  }
  void end_array() {
    out_ += ']';
    stack_.pop_back();
    after_key_ = false;
  }
  void key(const char* name) {
    prefix();
    write_string(name);
    out_ += ':';
    after_key_ = true;
  }
  void str(const std::string& value) {
    prefix();
    write_string(value);
  }
  void num(double value) {
    prefix();
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.6f", value);
    out_ += buffer;
  }
  void u64(uint64_t value) {
    prefix();
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%llu",
                  static_cast<unsigned long long>(value));
    out_ += buffer;
  }
  void i64(int64_t value) {
    prefix();
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%lld", static_cast<long long>(value));
    out_ += buffer;
  }
  void boolean(bool value) {
    prefix();
    out_ += value ? "true" : "false";
  }
  void null() {
    prefix();
    out_ += "null";
  }

  const std::string& text() const noexcept { return out_; }
  void clear() {
    out_.clear();
    stack_.clear();
    after_key_ = false;
  }

 private:
  void prefix() {
    if (after_key_) {
      after_key_ = false;
      return;
    }
    if (!stack_.empty()) {
      if (!stack_.back()) {
        out_ += ',';
      }
      stack_.back() = false;
    }
  }

  void write_string(const std::string& value) {
    out_ += '"';
    for (const char raw : value) {
      const unsigned char c = static_cast<unsigned char>(raw);
      switch (c) {
        case '"':
          out_ += "\\\"";
          break;
        case '\\':
          out_ += "\\\\";
          break;
        case '\n':
          out_ += "\\n";
          break;
        case '\r':
          out_ += "\\r";
          break;
        case '\t':
          out_ += "\\t";
          break;
        default:
          if (c < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
            out_ += buffer;
          } else {
            out_ += raw;
          }
      }
    }
    out_ += '"';
  }

  std::string out_;
  std::vector<bool> stack_;
  bool after_key_ = false;
};

}  // namespace hst
