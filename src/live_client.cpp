#include "live_client.h"

#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <utility>
#include <vector>

#include "tool_table.h"

namespace hst {
namespace {

uint64_t now_ns() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

// The ready line at startup has its own fixed wait; a query's reply wait is
// LiveClient::timeout_ns (--live-timeout-ms).
constexpr uint64_t kLiveStartTimeoutNs = 30ull * 1000000000ull;

bool write_all_fd(int fd, const char* data, size_t size) {
  size_t sent = 0;
  while (sent < size) {
    const ssize_t n = ::write(fd, data + sent, size - sent);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

// Reads one line from the helper's pipe before `deadline_ns`. Returns 1 for a
// line, 0 on timeout, -1 on end of file or error.
int read_line(int fd, uint64_t deadline_ns, std::string* buffer, std::string* line) {
  for (;;) {
    const size_t newline = buffer->find('\n');
    if (newline != std::string::npos) {
      *line = buffer->substr(0, newline);
      buffer->erase(0, newline + 1);
      if (!line->empty() && line->back() == '\r') {
        line->pop_back();
      }
      return 1;
    }
    const uint64_t now = now_ns();
    if (now >= deadline_ns) {
      return 0;
    }
    const uint64_t left_ms = (deadline_ns - now + 999999ull) / 1000000ull;
    struct pollfd pfd{fd, POLLIN, 0};
    const int ready = ::poll(&pfd, 1, left_ms > 2000 ? 2000 : static_cast<int>(left_ms));
    if (ready == 0) {
      continue;
    }
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      return -1;
    }
    char chunk[4096];
    const ssize_t got = ::read(fd, chunk, sizeof(chunk));
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      return -1;
    }
    if (got == 0) {
      return -1;
    }
    buffer->append(chunk, static_cast<size_t>(got));
    if (buffer->size() > 4u * 1024 * 1024) {
      return -1;
    }
  }
}

void close_helper_fds(LiveClient* live) {
  if (live->to_child >= 0) {
    ::close(live->to_child);
    live->to_child = -1;
  }
  if (live->from_child >= 0) {
    ::close(live->from_child);
    live->from_child = -1;
  }
}

// Reaps the child. With `force` the child is killed first; otherwise its
// stdin is already closed and it gets two seconds to leave, then SIGTERM.
void reap_helper(LiveClient* live, bool force) {
  if (live->pid <= 0) {
    live->pid = -1;
    return;
  }
  int status = 0;
  if (!force) {
    for (int attempt = 0; attempt < 100; ++attempt) {
      const pid_t got = ::waitpid(live->pid, &status, WNOHANG);
      if (got == live->pid || (got < 0 && errno != EINTR)) {
        live->pid = -1;
        return;
      }
      ::usleep(20000);
    }
    ::kill(live->pid, SIGTERM);
  } else {
    ::kill(live->pid, SIGKILL);
  }
  while (::waitpid(live->pid, &status, 0) < 0 && errno == EINTR) {
  }
  live->pid = -1;
}

// Ends a helper that still speaks the protocol: closing its stdin ends its
// input loop.
void stop_helper(LiveClient* live) {
  close_helper_fds(live);
  reap_helper(live, false);
}

// Ends a helper that stopped answering.
void abort_helper(LiveClient* live) {
  close_helper_fds(live);
  reap_helper(live, true);
}

// Forks and execs the stored helper command and waits for its readiness line.
// On failure everything is closed and reaped and `error` says what happened.
bool spawn_helper(LiveClient* live, std::string* error) {
  if (live->argv.empty()) {
    *error = "the live helper command is empty";
    return false;
  }
  std::vector<char*> argv;
  argv.reserve(live->argv.size() + 1);
  for (std::string& text : live->argv) {
    argv.push_back(text.data());
  }
  argv.push_back(nullptr);

  int input[2] = {-1, -1};
  int output[2] = {-1, -1};
  if (::pipe(input) != 0 || ::pipe(output) != 0) {
    *error = std::string("cannot create pipes: ") + std::strerror(errno);
    if (input[0] >= 0) {
      ::close(input[0]);
      ::close(input[1]);
    }
    if (output[0] >= 0) {
      ::close(output[0]);
      ::close(output[1]);
    }
    return false;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    *error = std::string("cannot fork: ") + std::strerror(errno);
    ::close(input[0]);
    ::close(input[1]);
    ::close(output[0]);
    ::close(output[1]);
    return false;
  }
  if (pid == 0) {
    ::dup2(input[0], STDIN_FILENO);
    ::dup2(output[1], STDOUT_FILENO);
    ::close(input[0]);
    ::close(input[1]);
    ::close(output[0]);
    ::close(output[1]);
    ::execvp(argv[0], argv.data());
    std::fprintf(stderr, "live helper exec failed for %s: %s\n", argv[0], std::strerror(errno));
    ::_exit(127);
  }
  ::close(input[0]);
  ::close(output[1]);
  live->pid = pid;
  live->to_child = input[1];
  live->from_child = output[0];

  const uint64_t deadline = now_ns() + kLiveStartTimeoutNs;
  std::string buffer;
  std::string first;
  const int got = read_line(live->from_child, deadline, &buffer, &first);
  if (got == 1 && first == "ready=1") {
    return true;
  }
  if (got == 0) {
    *error = "the live helper did not become ready in time";
  } else if (first.compare(0, 8, "ready=0 ") == 0) {
    *error = first.substr(8);
  } else if (first.rfind("ready=0", 0) == 0) {
    *error = "the live helper could not start";
  } else if (got < 0) {
    *error = "the live helper exited before it was ready (check --live-python and "
             "--live-script)";
  } else {
    *error = "unexpected greeting from the live helper";
  }
  abort_helper(live);
  return false;
}

constexpr int kExchangeOk = 0;
constexpr int kExchangeRefused = 1;  // the helper answered ok=0
constexpr int kExchangeTimeout = 2;
constexpr int kExchangeDead = 3;  // the helper's pipe closed

// One exchange with the running helper: sends the text, reads lines up to the
// "." line, and splits the ok=1 payload or the ok=0 error message.
int exchange(LiveClient* live, const std::string& text, std::string* payload,
             std::string* error) {
  const std::string line = text + "\n";
  if (!write_all_fd(live->to_child, line.data(), line.size())) {
    return kExchangeDead;
  }
  const uint64_t deadline = now_ns() + live->timeout_ns;
  std::string buffer;
  std::string reply;
  for (;;) {
    std::string row;
    const int got = read_line(live->from_child, deadline, &buffer, &row);
    if (got == 0) {
      return kExchangeTimeout;
    }
    if (got < 0) {
      return kExchangeDead;
    }
    if (row == ".") {
      break;
    }
    reply += row;
    reply += '\n';
  }
  const size_t first_end = reply.find('\n');
  const std::string head = first_end == std::string::npos ? reply : reply.substr(0, first_end);
  if (head == "ok=1") {
    *payload = first_end == std::string::npos ? std::string() : reply.substr(first_end + 1);
    return kExchangeOk;
  }
  if (head == "ok=0") {
    std::string message = first_end == std::string::npos ? std::string()
                                                         : reply.substr(first_end + 1);
    while (!message.empty() && message.back() == '\n') {
      message.pop_back();
    }
    if (message.compare(0, 6, "error=") == 0) {
      message = message.substr(6);
    }
    *error = message.empty() ? "the live helper failed" : message;
    return kExchangeRefused;
  }
  *error = "malformed reply from the live helper";
  return kExchangeRefused;
}

bool parse_embedding(const std::string& text, std::vector<float>* out) {
  out->clear();
  size_t begin = 0;
  for (;;) {
    const size_t comma = text.find(',', begin);
    const size_t stop = comma == std::string::npos ? text.size() : comma;
    double number = 0.0;
    if (!parse_double_text(text.substr(begin, stop - begin), &number)) {
      return false;
    }
    out->push_back(static_cast<float>(number));
    if (comma == std::string::npos) {
      break;
    }
    begin = comma + 1;
  }
  return true;
}

}  // namespace

void set_live_status(LiveClient* live, bool enabled, const std::string& error) {
  std::lock_guard<std::mutex> lock(live->status_mutex);
  live->enabled = enabled;
  live->error = error;
  if (enabled) {
    live->can_restart = true;
  }
}

bool live_available(LiveClient* live, std::string* error) {
  std::lock_guard<std::mutex> lock(live->status_mutex);
  if (live->enabled || live->can_restart) {
    return true;
  }
  *error = live->error.empty() ? "live search is off" : live->error;
  return false;
}

std::string one_line(const std::string& text) {
  std::string out = text;
  for (char& c : out) {
    if (c == '\n' || c == '\r' || c == '\t') {
      c = ' ';
    }
  }
  return out;
}

void shutdown_live(LiveClient* live) {
  std::lock_guard<std::mutex> io_lock(live->io_mutex);
  close_helper_fds(live);
  reap_helper(live, false);
  std::lock_guard<std::mutex> status_lock(live->status_mutex);
  live->enabled = false;
}

void start_live(LiveClient* live, const LiveOptions& options, const HybridIndex& index) {
  live->timeout_ns = static_cast<uint64_t>(options.timeout_ms) * 1000000ull;
  const std::string& index_path = index.tool_value("index.path");
  const std::string& vectors_path = index.tool_value("vectors.path");
  if (index_path.empty() || vectors_path.empty()) {
    set_live_status(live, false, "the saved tool table has no index.path or vectors.path");
    return;
  }
  live->argv = {
      options.python, options.script, "--serve",
      "--tool", index.tool_path(),
      "--engine-repo", index.engine_repo(),
      "--index", index_path,
      "--vectors", vectors_path,
      "--model-dir", options.model,
      "--k", std::to_string(index.tool_k()),
      "--nprobe", std::to_string(index.nprobe()),
  };
  std::lock_guard<std::mutex> io_lock(live->io_mutex);
  std::string error;
  if (!spawn_helper(live, &error)) {
    set_live_status(live, false, error);
    return;
  }
  set_live_status(live, true, "");
}

bool live_request(LiveClient* live, const std::string& text, std::string* payload,
                  std::string* error) {
  std::lock_guard<std::mutex> io_lock(live->io_mutex);
  std::string status_error;
  if (!live_available(live, &status_error)) {
    *error = status_error;
    return false;
  }
  bool running = false;
  {
    std::lock_guard<std::mutex> lock(live->status_mutex);
    running = live->enabled;
  }
  if (!running) {
    std::string spawn_error;
    if (!spawn_helper(live, &spawn_error)) {
      set_live_status(live, false, spawn_error);
      *error = "the live helper could not restart: " + spawn_error;
      return false;
    }
    set_live_status(live, true, "");
  }
  for (int attempt = 0; attempt < 2; ++attempt) {
    const int outcome = exchange(live, text, payload, error);
    if (outcome == kExchangeOk) {
      set_live_status(live, true, "");
      return true;
    }
    if (outcome == kExchangeRefused) {
      set_live_status(live, true, "");
      return false;
    }
    if (outcome == kExchangeTimeout) {
      abort_helper(live);
      set_live_status(live, false, "the live helper timed out");
      *error = "the live helper timed out";
      return false;
    }
    // Dead pipe: the helper exited or closed its streams. Restart it once.
    stop_helper(live);
    std::string spawn_error;
    if (!spawn_helper(live, &spawn_error)) {
      set_live_status(live, false, "the live helper exited; restart failed: " + spawn_error);
      *error = "the live helper exited and could not restart: " + spawn_error;
      return false;
    }
    set_live_status(live, true, "");
  }
  stop_helper(live);
  set_live_status(live, false, "the live helper exited");
  *error = "the live helper exited";
  return false;
}

bool parse_live_table(const std::string& payload, const HybridIndex& index, LiveQuery* live,
                      std::string* error) {
  ToolTable table;
  std::string parse_error;
  if (!parse_tool_table(payload, &table, &parse_error)) {
    *error = "the live helper reply is malformed: " + parse_error;
    return false;
  }
  const std::string* embedding_text = table.find("embedding");
  if (embedding_text == nullptr) {
    *error = "the live helper reply has no embedding";
    return false;
  }
  if (!parse_embedding(*embedding_text, &live->embedding)) {
    *error = "bad embedding in the live helper reply";
    return false;
  }
  if (live->embedding.size() != index.dim()) {
    *error = "the live embedding has the wrong dimension";
    return false;
  }

  std::string message;
  const auto require = [&](const char* key, std::string* value) -> bool {
    const std::string* found = table.find(key);
    if (found == nullptr) {
      message = std::string("the live tool table has no key ") + key;
      return false;
    }
    *value = *found;
    return true;
  };
  const auto require_u64 = [&](const char* key, uint64_t* value) -> bool {
    std::string text;
    if (!require(key, &text) || !parse_u64_text(text, value)) {
      message = std::string("the live tool table has a bad key ") + key;
      return false;
    }
    return true;
  };
  std::string tool;
  uint64_t ntotal = 0, dim = 0, nlist = 0, m = 0, kpq = 0, query_rows = 0;
  uint64_t topk_k = 0, nprobe = 0, tool_rows = 0, tool_queries = 0, min_rows = 0;
  uint64_t short_queries = 0, scanned = 0;
  double total_ms = 0.0;
  std::string total_text;
  if (!require("tool", &tool) || tool != "ivfpq_topk") {
    message = "the live helper did not run ivfpq_topk";
  } else if (!require_u64("index.ntotal", &ntotal) || ntotal != index.documents().size() ||
             !require_u64("index.dim", &dim) || dim != index.dim() ||
             !require_u64("index.nlist", &nlist) || nlist != index.index_nlist() ||
             !require_u64("index.m", &m) || m != index.index_m() ||
             !require_u64("index.kpq", &kpq) || kpq != index.index_kpq() ||
             !require_u64("queries.ntotal", &query_rows) || query_rows != 1) {
    if (message.empty()) {
      message = "the live helper ran against a different index";
    }
  } else if (!require_u64("topk.k", &topk_k) || topk_k != index.tool_k() ||
             !require_u64("topk.nprobe", &nprobe) || nprobe != index.nprobe()) {
    if (message.empty()) {
      message = "the live tool ran with a different k or nprobe";
    }
  } else if (!require_u64("topk.rows", &tool_rows) ||
             !require_u64("topk.queries", &tool_queries) || tool_queries != 1 ||
             !require_u64("topk.min_rows_per_query", &min_rows) ||
             !require_u64("topk.short_queries", &short_queries) ||
             !require_u64("topk.scanned_vectors", &scanned) ||
             !require("topk.total_ms", &total_text) ||
             !parse_double_text(total_text, &total_ms) || total_ms < 0.0) {
    if (message.empty()) {
      message = "the live tool table has bad topk keys";
    }
  }
  if (!message.empty()) {
    *error = message;
    return false;
  }

  std::vector<VectorHit> hits;
  std::vector<char> seen(static_cast<size_t>(index.documents().size()), 0);
  double last_adc = -1.0;
  for (const ToolRow& row : table.rows) {
    if (row.query != 0 || row.rank != hits.size() + 1 ||
        row.doc >= index.documents().size()) {
      *error = "the live tool table has a bad row";
      return false;
    }
    if (seen[row.doc] != 0) {
      *error = "the live tool table repeats a document id";
      return false;
    }
    seen[row.doc] = 1;
    if (!hits.empty() && row.adc < last_adc) {
      *error = "the live tool rows are not ordered by ADC distance";
      return false;
    }
    last_adc = row.adc;
    hits.push_back(VectorHit{row.doc, row.rank, static_cast<float>(row.adc),
                             static_cast<float>(row.exact)});
  }
  if (hits.empty()) {
    *error = "the live tool table has no rows";
    return false;
  }
  if (tool_rows != hits.size() || min_rows != hits.size() ||
      short_queries != (hits.size() == topk_k ? 0 : 1)) {
    *error = "the live tool row counts do not match its table";
    return false;
  }
  live->vector.hits = std::move(hits);
  live->vector.topk_k = static_cast<uint32_t>(topk_k);
  live->vector.nprobe = static_cast<uint32_t>(nprobe);
  live->vector.rows = tool_rows;
  live->vector.min_rows_per_query = static_cast<uint32_t>(min_rows);
  live->vector.short_queries = short_queries;
  live->vector.scanned_vectors = scanned;
  live->vector.total_ms = total_ms;
  return true;
}

}  // namespace hst
