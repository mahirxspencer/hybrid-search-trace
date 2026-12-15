// The demo server: one page, one trace endpoint, one thread pool.
//
//   GET /                     the one-page viewer (web/index.html)
//   GET /api/queries          the query ids, titles and texts
//   GET /api/trace?id=N&k=10  the live trace for query N
//   GET /api/stats            corpus, engine tool, index and pool counters
//   GET /bench.json           the measured numbers, if `make bench` ran
//   GET /traces/<file>.json   a trace file written by `make bench`, if present
//   GET /api/search?q=TEXT    live trace for a typed query: embed the text,
//                             run ivfpq_topk on it, BM25 + RRF + re-rank
//   GET /healthz              "ok"
//
// A saved-query trace is computed per request through the same
// `HybridIndex::search` and `trace_json` the benchmark uses: BM25, the saved
// vector list from `ivfpq_topk`, RRF, exact re-rank over the saved embeddings,
// JSON. The load test measures that path; the vector list itself is the
// engine tool's output, run once by `make vector`.
//
// A live query uses the same pipeline, but its vector list is fresh: one
// helper process (`scripts/live_vector.py`, started with the server and
// shared under a mutex) embeds the text with the same ONNX MiniLM model,
// runs `ivfpq_topk` on the packed index and returns the tool's table plus the
// embedding. The server then scans all embeddings for the live query's exact
// top-10, and runs BM25 on the text, RRF and the exact re-rank.
//
// Concurrency is a fixed pool: `--threads` workers, each with its own BM25
// score array. Accepted connections wait in one queue; a worker serves a
// whole keep-alive connection before taking the next.
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <ctime>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hybrid.h"
#include "json.h"

namespace {

using namespace hst;

constexpr size_t kErrorCap = 512;
constexpr size_t kMaxHeaderBytes = 16384;
constexpr uint32_t kDefaultLiveTimeoutMs = 30000;

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

uint64_t now_ns() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct Args {
  std::string docs = "data/docs.tsv";
  std::string queries = "data/queries.tsv";
  std::string embeddings = "data/embeddings.npy";
  std::string query_embeddings = "data/query_embeddings.npy";
  std::string vector_topk = "data/vector_top100.tsv";
  std::string groundtruth = "data/groundtruth.tsv";
  std::string web = "web/index.html";
  std::string bench = "bench/bench.json";
  std::string traces = "traces";
  std::string live_script = "scripts/live_vector.py";
  std::string live_model = "data/model";
  std::string live_python = "python3";
  uint32_t live_timeout_ms = kDefaultLiveTimeoutMs;
  bool no_live = false;
  uint32_t port = 8080;
  uint32_t threads = 4;
  uint32_t k = 10;
  uint32_t depth = 100;
  bool help = false;
};

void print_usage(const char* program) {
  std::printf(
      "usage: %s [--docs FILE] [--queries FILE] [--embeddings FILE]\n"
      "          [--query-embeddings FILE] [--vector-topk FILE] [--groundtruth FILE]\n"
      "          [--web FILE] [--bench FILE] [--traces DIR]\n"
      "          [--live-script FILE] [--live-model DIR] [--live-python CMD] [--no-live]\n"
      "          [--live-timeout-ms 30000]\n"
      "          [--port 8080] [--threads 4] [--k 10] [--depth 100]\n"
      "\n"
      "Serves the viewer at /, a trace for a saved query at /api/trace?id=N and\n"
      "a live trace for a typed query at /api/search?q=TEXT. --port 0 binds an\n"
      "ephemeral port and prints the one it got. --no-live turns the typed-query\n"
      "helper off; without it the server starts --live-script with --live-python\n"
      "and reports live.enabled=0 if the helper cannot start.\n"
      "--live-timeout-ms is how long one live query waits for the helper's reply.\n",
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
    } else if (std::strcmp(arg, "--web") == 0) {
      if (!take()) return false;
      out->web = value;
    } else if (std::strcmp(arg, "--bench") == 0) {
      if (!take()) return false;
      out->bench = value;
    } else if (std::strcmp(arg, "--traces") == 0) {
      if (!take()) return false;
      out->traces = value;
    } else if (std::strcmp(arg, "--live-script") == 0) {
      if (!take()) return false;
      out->live_script = value;
    } else if (std::strcmp(arg, "--live-model") == 0) {
      if (!take()) return false;
      out->live_model = value;
    } else if (std::strcmp(arg, "--live-python") == 0) {
      if (!take()) return false;
      out->live_python = value;
    } else if (std::strcmp(arg, "--live-timeout-ms") == 0) {
      if (!take() || !parse_u32(value, &out->live_timeout_ms) ||
          out->live_timeout_ms == 0 || out->live_timeout_ms > 3600000) {
        std::snprintf(err, err_cap, "--live-timeout-ms must be in 1..3600000");
        return false;
      }
    } else if (std::strcmp(arg, "--no-live") == 0) {
      out->no_live = true;
    } else if (std::strcmp(arg, "--port") == 0) {
      if (!take() || !parse_u32(value, &out->port) || out->port > 65535) {
        std::snprintf(err, err_cap, "--port must be in 0..65535");
        return false;
      }
    } else if (std::strcmp(arg, "--threads") == 0) {
      if (!take() || !parse_u32(value, &out->threads) || out->threads == 0 ||
          out->threads > 64) {
        std::snprintf(err, err_cap, "--threads must be in 1..64");
        return false;
      }
    } else if (std::strcmp(arg, "--k") == 0) {
      if (!take() || !parse_u32(value, &out->k) || out->k == 0 || out->k > 100) {
        std::snprintf(err, err_cap, "--k must be in 1..100");
        return false;
      }
    } else if (std::strcmp(arg, "--depth") == 0) {
      if (!take() || !parse_u32(value, &out->depth) || out->depth == 0 ||
          out->depth > 100) {
        std::snprintf(err, err_cap, "--depth must be in 1..100");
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

bool read_text(const std::string& path, std::string* out) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  out->clear();
  char buffer[8192];
  size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    out->append(buffer, got);
  }
  std::fclose(file);
  return true;
}

// --- live typed queries -----------------------------------------------------

constexpr uint32_t kLiveTruthK = 10;
constexpr size_t kMaxLiveQueryBytes = 400;

// One helper child process, shared by the worker threads. One exchange at a
// time is serialized by `io_mutex`; `enabled`, `can_restart` and `error` are
// guarded by `status_mutex` and never held across helper I/O, so /api/stats
// answers while a live query runs. Protocol (one query text per line):
//   stdout: ready=1 once (or ready=0 <reason>), then per text
//             ok=1 / embedding=<dim floats> / <tool key block and TSV> / .
//           or ok=0 / error=<message> / .
// A helper that exits is started again on the next live request; a helper
// that does not answer a query within `timeout_ns` (--live-timeout-ms) is
// killed. The ready line at startup has its own fixed wait.
constexpr uint64_t kLiveStartTimeoutNs = 30ull * 1000000000ull;

struct LiveClient {
  std::mutex io_mutex;      // serializes helper exchanges and restarts
  std::mutex status_mutex;  // guards enabled, can_restart, error
  std::vector<std::string> argv;  // helper command, kept for a restart
  uint64_t timeout_ns = static_cast<uint64_t>(kDefaultLiveTimeoutMs) * 1000000ull;
  pid_t pid = -1;
  int to_child = -1;
  int from_child = -1;
  bool enabled = false;
  bool can_restart = false;
  std::string error;
};

void set_live_status(LiveClient* live, bool enabled, const std::string& error) {
  std::lock_guard<std::mutex> lock(live->status_mutex);
  live->enabled = enabled;
  live->error = error;
  if (enabled) {
    live->can_restart = true;
  }
}

// True when a live request can be tried now: the helper is running, or it ran
// before and can be started again. Otherwise `error` says why not.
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

std::string error_json(const std::string& message) {
  Json json;
  json.begin_object();
  json.key("error");
  json.str(message);
  json.end_object();
  return json.text();
}

bool parse_uint_string(const std::string& text, uint64_t* out) noexcept {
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

bool parse_real_string(const std::string& text, double* out) noexcept {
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

void shutdown_live(LiveClient* live) {
  std::lock_guard<std::mutex> io_lock(live->io_mutex);
  close_helper_fds(live);
  reap_helper(live, false);
  std::lock_guard<std::mutex> status_lock(live->status_mutex);
  live->enabled = false;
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

// Builds the helper command from the index's recorded tool paths and starts
// it. A failure turns live search off and keeps `live->error` for the log,
// /api/stats and /api/search; the server still serves saved queries.
void start_live(LiveClient* live, const Args& args, const HybridIndex& index) {
  live->timeout_ns = static_cast<uint64_t>(args.live_timeout_ms) * 1000000ull;
  const std::string& index_path = index.tool_value("index.path");
  const std::string& vectors_path = index.tool_value("vectors.path");
  if (index_path.empty() || vectors_path.empty()) {
    set_live_status(live, false, "the saved tool table has no index.path or vectors.path");
    return;
  }
  live->argv = {
      args.live_python, args.live_script, "--serve",
      "--tool", index.tool_path(),
      "--engine-repo", index.engine_repo(),
      "--index", index_path,
      "--vectors", vectors_path,
      "--model-dir", args.live_model,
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

constexpr int kExchangeOk = 0;
constexpr int kExchangeRefused = 1;  // the helper answered ok=0
constexpr int kExchangeTimeout = 2;
constexpr int kExchangeDead = 3;     // the helper's pipe closed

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

// Sends one normalised text to the helper and waits (up to `live->timeout_ns`)
// for its reply. A helper that exited is replaced and the text is tried once
// more; a helper that times out is killed and the next request starts a new one.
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

// Parses one helper reply: the embedding line, the tool's key block and its
// TSV rows. The reply must describe one run of ivfpq_topk against this index;
// every key and row is checked before the data reaches the search.
bool parse_live_table(const std::string& payload, const HybridIndex& index, LiveQuery* live,
                      std::string* error) {
  const std::string header = "query\trank\tid\tadc_dist\texact_dist";
  std::vector<std::string> lines;
  size_t start = 0;
  while (start < payload.size()) {
    size_t end = payload.find('\n', start);
    if (end == std::string::npos) {
      end = payload.size();
    }
    if (end > start) {
      lines.push_back(payload.substr(start, end - start));
    }
    start = end + 1;
  }
  std::unordered_map<std::string, std::string> keys;
  bool has_embedding = false;
  size_t at = 0;
  for (; at < lines.size() && lines[at] != header; ++at) {
    const size_t equal = lines[at].find('=');
    if (equal == std::string::npos || equal == 0) {
      *error = "bad line in the live tool table";
      return false;
    }
    const std::string key = lines[at].substr(0, equal);
    const std::string value = lines[at].substr(equal + 1);
    if (key != "embedding") {
      keys[key] = value;
      continue;
    }
    live->embedding.clear();
    size_t begin = 0;
    for (;;) {
      const size_t comma = value.find(',', begin);
      const size_t stop = comma == std::string::npos ? value.size() : comma;
      double number = 0.0;
      if (!parse_real_string(value.substr(begin, stop - begin), &number)) {
        *error = "bad embedding in the live helper reply";
        return false;
      }
      live->embedding.push_back(static_cast<float>(number));
      if (comma == std::string::npos) {
        break;
      }
      begin = comma + 1;
    }
    has_embedding = true;
  }
  if (at >= lines.size()) {
    *error = "the live tool table has no column line";
    return false;
  }
  if (!has_embedding) {
    *error = "the live helper reply has no embedding";
    return false;
  }
  if (live->embedding.size() != index.dim()) {
    *error = "the live embedding has the wrong dimension";
    return false;
  }

  std::string message;
  const auto require = [&](const char* key, std::string* value) -> bool {
    const auto it = keys.find(key);
    if (it == keys.end()) {
      message = std::string("the live tool table has no key ") + key;
      return false;
    }
    *value = it->second;
    return true;
  };
  const auto require_u64 = [&](const char* key, uint64_t* value) -> bool {
    std::string text;
    if (!require(key, &text) || !parse_uint_string(text, value)) {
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
             !parse_real_string(total_text, &total_ms) || total_ms < 0.0) {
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
  for (size_t row = at + 1; row < lines.size(); ++row) {
    std::vector<std::string> fields;
    size_t field_start = 0;
    for (;;) {
      const size_t tab = lines[row].find('\t', field_start);
      if (tab == std::string::npos) {
        fields.push_back(lines[row].substr(field_start));
        break;
      }
      fields.push_back(lines[row].substr(field_start, tab - field_start));
      field_start = tab + 1;
    }
    uint64_t query = 0, rank = 0, doc = 0;
    double adc = 0.0, exact = 0.0;
    if (fields.size() != 5 || !parse_uint_string(fields[0], &query) || query != 0 ||
        !parse_uint_string(fields[1], &rank) || rank != hits.size() + 1 ||
        !parse_uint_string(fields[2], &doc) || doc >= index.documents().size() ||
        !parse_real_string(fields[3], &adc) || !parse_real_string(fields[4], &exact)) {
      *error = "the live tool table has a bad row";
      return false;
    }
    if (seen[static_cast<size_t>(doc)] != 0) {
      *error = "the live tool table repeats a document id";
      return false;
    }
    seen[static_cast<size_t>(doc)] = 1;
    if (!hits.empty() && adc < last_adc) {
      *error = "the live tool rows are not ordered by ADC distance";
      return false;
    }
    last_adc = adc;
    hits.push_back(VectorHit{static_cast<uint32_t>(doc), static_cast<uint32_t>(rank),
                             static_cast<float>(adc), static_cast<float>(exact)});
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

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Percent-decodes a query-string value; '+' is a space. A NUL byte or a bad
// %XX escape is rejected.
bool url_decode(const std::string& in, std::string* out) {
  out->clear();
  out->reserve(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    const char c = in[i];
    if (c == '+') {
      out->push_back(' ');
    } else if (c == '%') {
      if (i + 2 >= in.size()) {
        return false;
      }
      const int high = hex_digit(in[i + 1]);
      const int low = hex_digit(in[i + 2]);
      if (high < 0 || low < 0) {
        return false;
      }
      const int value = high * 16 + low;
      if (value == 0) {
        return false;
      }
      out->push_back(static_cast<char>(value));
      i += 2;
    } else {
      out->push_back(c);
    }
  }
  return true;
}

// Reads one UTF-8 code point at *i into `length` bytes. Rejects bad
// continuation bytes, overlong forms, surrogates, values above U+10FFFF and
// truncated sequences.
bool utf8_next(const std::string& text, size_t* i, size_t* length) {
  const unsigned char c = static_cast<unsigned char>(text[*i]);
  if (c < 0x80) {
    *length = 1;
    return true;
  }
  size_t need = 0;
  unsigned int code = 0;
  if (c >= 0xC2 && c <= 0xDF) {
    need = 2;
    code = c & 0x1Fu;
  } else if (c >= 0xE0 && c <= 0xEF) {
    need = 3;
    code = c & 0x0Fu;
  } else if (c >= 0xF0 && c <= 0xF4) {
    need = 4;
    code = c & 0x07u;
  } else {
    return false;
  }
  if (*i + need > text.size()) {
    return false;
  }
  for (size_t k = 1; k < need; ++k) {
    const unsigned char next = static_cast<unsigned char>(text[*i + k]);
    if ((next & 0xC0u) != 0x80u) {
      return false;
    }
    code = (code << 6) | (next & 0x3Fu);
  }
  if ((need == 3 && code < 0x800u) || (need == 4 && code < 0x10000u) ||
      code > 0x10FFFFu || (code >= 0xD800u && code <= 0xDFFFu)) {
    return false;
  }
  *length = need;
  return true;
}

// One line, no control characters, single spaces, at most kMaxLiveQueryBytes
// bytes cut on a code point boundary. Returns false for invalid UTF-8; the
// caller answers 400 and never sends such text to the helper.
bool normalize_query(std::string* text) {
  std::string clean;
  clean.reserve(text->size());
  bool pending_space = false;
  size_t i = 0;
  while (i < text->size()) {
    size_t length = 0;
    if (!utf8_next(*text, &i, &length)) {
      return false;
    }
    unsigned char c = static_cast<unsigned char>((*text)[i]);
    if (length == 1 && (c < 0x20 || c == 0x7f)) {
      c = ' ';
    }
    if (length == 1 && c == ' ') {
      pending_space = !clean.empty();
      i += length;
      continue;
    }
    if (pending_space) {
      if (clean.size() + 1 > kMaxLiveQueryBytes) {
        break;
      }
      clean.push_back(' ');
      pending_space = false;
    }
    if (clean.size() + length > kMaxLiveQueryBytes) {
      break;
    }
    clean.append(*text, i, length);
    i += length;
  }
  while (!clean.empty() && clean.back() == ' ') {
    clean.pop_back();
  }
  *text = std::move(clean);
  return true;
}

struct Server {
  HybridIndex* index = nullptr;
  Config config;
  std::vector<HybridIndex::Worker>* workers = nullptr;
  std::string web_html;
  std::string bench_path;
  std::string traces_dir;
  std::string queries_json;
  LiveClient* live = nullptr;
  int listen_fd = -1;
  uint32_t threads = 0;
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<int> pending;
  bool stopping = false;
};

struct WorkerArg {
  Server* server = nullptr;
  uint32_t lane = 0;
};

std::string response(int status, const char* reason, const char* type,
                     const std::string& body, bool keep_alive) {
  char head[512];
  std::snprintf(head, sizeof(head),
                "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                "Connection: %s\r\nCache-Control: no-store\r\n\r\n",
                status, reason, type, body.size(), keep_alive ? "keep-alive" : "close");
  std::string out = head;
  out += body;
  return out;
}

bool send_all(int fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

std::string param(const std::string& query, const char* name) {
  const std::string key = std::string(name) + "=";
  size_t start = 0;
  while (start < query.size()) {
    size_t end = query.find('&', start);
    if (end == std::string::npos) {
      end = query.size();
    }
    if (query.compare(start, key.size(), key) == 0) {
      return query.substr(start + key.size(), end - start - key.size());
    }
    start = end + 1;
  }
  return std::string();
}

std::string stats_json(Server& server) {
  const HybridIndex& index = *server.index;
  Json json;
  json.begin_object();
  json.key("docs");
  json.u64(index.documents().size());
  json.key("queries");
  json.u64(index.queries().size());
  json.key("vocab");
  json.u64(index.bm25().vocab());
  json.key("avg_tokens");
  json.num(index.bm25().avg_len());
  json.key("dim");
  json.u64(index.dim());
  json.key("nlist");
  json.u64(index.index_nlist());
  json.key("m");
  json.u64(index.index_m());
  json.key("kpq");
  json.u64(index.index_kpq());
  json.key("index_bytes");
  json.u64(index.tool_index_bytes());
  json.key("nprobe");
  json.u64(index.nprobe());
  json.key("engine_commit");
  json.str(index.engine_commit());
  json.key("tool");
  json.str("ivfpq_topk");
  json.key("tool_rows");
  json.u64(index.tool_rows());
  json.key("tool_total_ms");
  json.num(index.tool_total_ms());
  json.key("threads");
  json.u64(server.threads);
  json.key("k");
  json.u64(server.config.k);
  json.key("depth");
  json.u64(server.config.depth);
  json.key("rrf_k");
  json.num(server.config.rrf_k);
  json.key("bm25_k1");
  json.num(server.config.bm25.k1);
  json.key("bm25_b");
  json.num(server.config.bm25.b);
  bool live_ready = false;
  std::string live_error;
  if (server.live != nullptr) {
    live_ready = live_available(server.live, &live_error);
    if (live_ready) {
      live_error.clear();
    }
  } else {
    live_error = "disabled by --no-live";
  }
  json.key("live");
  json.boolean(live_ready);
  json.key("live_error");
  json.str(live_error);
  json.end_object();
  return json.text();
}

void serve_connection(Server& server, HybridIndex::Worker& worker, int fd) {
  std::string buffer;
  char chunk[4096];
  for (;;) {
    size_t header_end = buffer.find("\r\n\r\n");
    while (header_end == std::string::npos) {
      if (buffer.size() > kMaxHeaderBytes) {
        send_all(fd, response(400, "Bad Request", "application/json",
                              "{\"error\":\"header too large\"}", false));
        return;
      }
      struct pollfd pfd{fd, POLLIN, 0};
      const int ready = ::poll(&pfd, 1, 500);
      if (ready == 0) {
        if (g_stop != 0) {
          return;
        }
        continue;
      }
      if (ready < 0) {
        if (errno == EINTR) {
          continue;
        }
        return;
      }
      const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
      if (got <= 0) {
        return;
      }
      buffer.append(chunk, static_cast<size_t>(got));
      header_end = buffer.find("\r\n\r\n");
    }

    const std::string header = buffer.substr(0, header_end);
    buffer.erase(0, header_end + 4);
    const size_t line_end = header.find("\r\n");
    const std::string request_line = header.substr(0, line_end);
    bool keep_alive = true;
    std::string lowered = header;
    for (char& c : lowered) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lowered.find("connection: close") != std::string::npos) {
      keep_alive = false;
    }

    const size_t first_space = request_line.find(' ');
    const size_t second_space =
        first_space == std::string::npos ? std::string::npos
                                         : request_line.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos ||
        request_line.compare(0, first_space, "GET") != 0) {
      send_all(fd, response(400, "Bad Request", "application/json",
                            "{\"error\":\"only GET is supported\"}", false));
      return;
    }
    std::string target =
        request_line.substr(first_space + 1, second_space - first_space - 1);
    std::string query;
    const size_t question = target.find('?');
    if (question != std::string::npos) {
      query = target.substr(question + 1);
      target = target.substr(0, question);
    }

    std::string body;
    const char* type = "application/json";
    int status = 200;
    const char* reason = "OK";
    if (target == "/") {
      body = server.web_html;
      type = "text/html; charset=utf-8";
    } else if (target == "/healthz") {
      body = "ok\n";
      type = "text/plain; charset=utf-8";
    } else if (target == "/api/queries") {
      body = server.queries_json;
    } else if (target == "/api/stats") {
      body = stats_json(server);
    } else if (target == "/bench.json") {
      if (!read_text(server.bench_path, &body)) {
        status = 404;
        reason = "Not Found";
        body = "{\"error\":\"bench.json is missing; run make bench\"}";
      }
    } else if (target.compare(0, 8, "/traces/") == 0) {
      // The written trace files, served as-is; the viewer tries these first
      // and falls back to the live /api/trace when a file is absent.
      const std::string name = target.substr(8);
      bool safe = !name.empty() && name.size() <= 64;
      for (size_t i = 0; safe && i < name.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        safe = std::isalnum(c) != 0 || c == '.' || c == '-';
      }
      if (!safe || !read_text(server.traces_dir + "/" + name, &body)) {
        status = 404;
        reason = "Not Found";
        body = "{\"error\":\"no such trace file\"}";
      }
    } else if (target == "/api/search") {
      const std::string q_text = param(query, "q");
      const std::string k_text = param(query, "k");
      uint32_t k = server.config.k;
      std::string text;
      const bool decoded = url_decode(q_text, &text);
      const bool valid_text = decoded && normalize_query(&text);
      bool live_ready = false;
      std::string live_error_text;
      if (server.live != nullptr) {
        live_ready = live_available(server.live, &live_error_text);
      } else {
        live_error_text = "disabled by --no-live";
      }
      if (!decoded) {
        status = 400;
        reason = "Bad Request";
        body = error_json("q is not valid URL encoding");
      } else if (!valid_text) {
        status = 400;
        reason = "Bad Request";
        body = error_json("q is not valid UTF-8");
      } else if (text.empty()) {
        status = 400;
        reason = "Bad Request";
        body = error_json("q is required (type a query to search live)");
      } else if (!k_text.empty() &&
                 (!parse_u32(k_text.c_str(), &k) || k == 0 || k > server.config.depth)) {
        status = 400;
        reason = "Bad Request";
        body = error_json("k must be in 1..depth");
      } else if (!live_ready) {
        status = 503;
        reason = "Service Unavailable";
        body = error_json("live search is not enabled: " +
                          (live_error_text.empty() ? std::string("the helper is off")
                                                   : live_error_text));
      } else {
        Config config = server.config;
        config.k = k;
        LiveQuery live_query;
        live_query.text = text;
        std::string payload;
        std::string live_error_msg;
        if (!live_request(server.live, text, &payload, &live_error_msg)) {
          status = 502;
          reason = "Bad Gateway";
          body = error_json("live vector search failed: " + live_error_msg);
        } else if (!parse_live_table(payload, *server.index, &live_query, &live_error_msg)) {
          status = 502;
          reason = "Bad Gateway";
          body = error_json("live vector search failed: " + live_error_msg);
        } else {
          char err[kErrorCap] = {};
          Result result;
          if (!server.index->exact_topk_live(live_query.embedding, kLiveTruthK,
                                             &live_query.ground_truth, err, sizeof(err)) ||
              !server.index->search_live(live_query, config, &worker, &result, err,
                                         sizeof(err))) {
            status = 500;
            reason = "Internal Server Error";
            body = error_json(err);
          } else {
            body = server.index->trace_json_live(live_query, config, result);
          }
        }
      }
    } else if (target == "/api/trace") {
      const std::string id_text = param(query, "id");
      const std::string k_text = param(query, "k");
      uint32_t id = 0;
      uint32_t k = server.config.k;
      if (id_text.empty() || !parse_u32(id_text.c_str(), &id)) {
        status = 400;
        reason = "Bad Request";
        body = "{\"error\":\"id is required\"}";
      } else if (!k_text.empty() && (!parse_u32(k_text.c_str(), &k) || k == 0 ||
                                     k > server.config.depth)) {
        status = 400;
        reason = "Bad Request";
        body = "{\"error\":\"k must be in 1..depth\"}";
      } else if (id >= server.index->queries().size()) {
        status = 404;
        reason = "Not Found";
        body = "{\"error\":\"no such query\"}";
      } else {
        Config config = server.config;
        config.k = k;
        Result result;
        char err[kErrorCap] = {};
        if (!server.index->search(id, config, &worker, &result, err, sizeof(err))) {
          status = 500;
          reason = "Internal Server Error";
          body = std::string("{\"error\":\"") + err + "\"}";
        } else {
          body = server.index->trace_json(id, config, result);
        }
      }
    } else {
      status = 404;
      reason = "Not Found";
      body = "{\"error\":\"not found\"}";
    }

    if (!send_all(fd, response(status, reason, type, body, keep_alive))) {
      return;
    }
    if (!keep_alive) {
      return;
    }
  }
}

void* worker_main(void* raw) {
  WorkerArg* arg = static_cast<WorkerArg*>(raw);
  Server& server = *arg->server;
  HybridIndex::Worker& worker = (*server.workers)[arg->lane];
  for (;;) {
    int fd = -1;
    {
      std::unique_lock<std::mutex> lock(server.mutex);
      server.cv.wait(lock, [&server] { return server.stopping || !server.pending.empty(); });
      if (server.pending.empty()) {
        if (server.stopping) {
          return nullptr;
        }
        continue;
      }
      fd = server.pending.front();
      server.pending.pop_front();
    }
    serve_connection(server, worker, fd);
    ::close(fd);
  }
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

  std::printf("tool=hybridd\n");
  HybridIndex index;
  const uint64_t open_started = now_ns();
  if (!index.open(args.docs, args.queries, args.embeddings, args.query_embeddings,
                  args.vector_topk, args.groundtruth, err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    return 2;
  }
  const double open_ms = static_cast<double>(now_ns() - open_started) / 1e6;
  if (args.depth > index.tool_k()) {
    std::fprintf(stderr, "error: depth %u exceeds the engine tool's top-k %u\n", args.depth,
                 index.tool_k());
    return 2;
  }

  // Set before the helper is forked so the child starts with default signals.
  struct sigaction action {};
  action.sa_handler = handle_signal;
  ::sigaction(SIGINT, &action, nullptr);
  ::sigaction(SIGTERM, &action, nullptr);
  struct sigaction ignore {};
  ignore.sa_handler = SIG_IGN;
  ::sigaction(SIGPIPE, &ignore, nullptr);

  Server server;
  server.index = &index;
  server.config.k = args.k;
  server.config.depth = args.depth;
  server.threads = args.threads;
  server.bench_path = args.bench;
  server.traces_dir = args.traces;
  std::vector<HybridIndex::Worker> workers(args.threads);
  server.workers = &workers;
  for (uint32_t lane = 0; lane < args.threads; ++lane) {
    if (!index.make_worker(&workers[lane], err, sizeof(err))) {
      std::fprintf(stderr, "error: %s\n", err);
      return 2;
    }
  }
  if (!read_text(args.web, &server.web_html)) {
    std::fprintf(stderr, "error: cannot read %s\n", args.web.c_str());
    return 2;
  }

  // Start the live-query helper before the listening socket exists, so the
  // child inherits no server descriptors. A failure only turns live search off.
  LiveClient live;
  if (args.no_live) {
    set_live_status(&live, false, "disabled by --no-live");
  } else {
    start_live(&live, args, index);
  }
  server.live = &live;

  Json queries;
  queries.begin_array();
  for (const Query& query : index.queries()) {
    queries.begin_object();
    queries.key("id");
    queries.u64(query.id);
    queries.key("title");
    queries.str(query.title);
    queries.key("text");
    queries.str(query.text);
    queries.end_object();
  }
  queries.end_array();
  server.queries_json = queries.text();

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::fprintf(stderr, "error: socket: %s\n", std::strerror(errno));
    return 2;
  }
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(args.port));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    std::fprintf(stderr, "error: bind 127.0.0.1:%u: %s\n", args.port, std::strerror(errno));
    return 2;
  }
  if (::listen(listen_fd, 128) != 0) {
    std::fprintf(stderr, "error: listen: %s\n", std::strerror(errno));
    return 2;
  }
  socklen_t address_bytes = sizeof(address);
  ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&address), &address_bytes);
  const uint32_t port = ntohs(address.sin_port);
  server.listen_fd = listen_fd;

  std::printf("corpus.docs=%llu\n", static_cast<unsigned long long>(index.documents().size()));
  std::printf("corpus.vocab=%llu\n", static_cast<unsigned long long>(index.bm25().vocab()));
  std::printf("corpus.avg_tokens=%.3f\n", index.bm25().avg_len());
  std::printf("engine.commit=%s\n", index.engine_commit().c_str());
  std::printf("engine.nprobe=%u\n", index.nprobe());
  std::printf("live.enabled=%d\n", live.enabled ? 1 : 0);
  if (!live.enabled) {
    std::printf("live.error=%s\n", one_line(live.error).c_str());
  }
  std::printf("index.dim=%u\n", index.dim());
  std::printf("index.nlist=%llu\n", static_cast<unsigned long long>(index.index_nlist()));
  std::printf("index.m=%llu\n", static_cast<unsigned long long>(index.index_m()));
  std::printf("index.kpq=%llu\n", static_cast<unsigned long long>(index.index_kpq()));
  std::printf("index.bytes=%llu\n", static_cast<unsigned long long>(index.tool_index_bytes()));
  std::printf("index.open_ms=%.3f\n", open_ms);
  std::printf("server.threads=%u\n", args.threads);
  std::printf("server.depth=%u\n", args.depth);
  std::printf("server.port=%u\n", port);
  std::printf("server.url=http://127.0.0.1:%u/\n", port);
  std::printf("server.ready=1\n");
  std::fflush(stdout);

  std::vector<pthread_t> threads(args.threads);
  std::vector<WorkerArg> worker_args(args.threads);
  for (uint32_t lane = 0; lane < args.threads; ++lane) {
    worker_args[lane].server = &server;
    worker_args[lane].lane = lane;
    if (::pthread_create(&threads[lane], nullptr, worker_main, &worker_args[lane]) != 0) {
      std::fprintf(stderr, "error: cannot create worker %u\n", lane);
      return 2;
    }
  }

  while (g_stop == 0) {
    struct pollfd pfd{listen_fd, POLLIN, 0};
    const int ready = ::poll(&pfd, 1, 200);
    if (ready <= 0) {
      continue;
    }
    const int fd = ::accept(listen_fd, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    {
      std::lock_guard<std::mutex> lock(server.mutex);
      if (server.pending.size() >= 256) {
        ::close(fd);
        continue;
      }
      server.pending.push_back(fd);
    }
    server.cv.notify_one();
  }

  {
    std::lock_guard<std::mutex> lock(server.mutex);
    server.stopping = true;
  }
  server.cv.notify_all();
  ::close(listen_fd);
  for (uint32_t lane = 0; lane < args.threads; ++lane) {
    ::pthread_join(threads[lane], nullptr);
  }
  shutdown_live(&live);
  std::printf("server.stopped=1\n");
  return 0;
}
