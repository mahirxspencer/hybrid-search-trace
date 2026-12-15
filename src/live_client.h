// The live-query helper: one persistent child process (scripts/live_vector.py
// or the offline stub) that embeds a typed query and runs disk-ivfpq's
// `ivfpq_topk` tool on it.
//
// Protocol (one query text per line on the helper's stdin):
//   stdout: ready=1 once (or ready=0 <reason>), then per text
//             ok=1 / embedding=<dim floats> / <tool key block and TSV> / .
//           or ok=0 / error=<message> / .
// A helper that exits is started again on the next live request; a helper
// that does not answer a query within its timeout is killed, and the next
// request starts a new one. One helper serves one exchange at a time, shared
// by the server's worker threads under `io_mutex`.
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "hybrid.h"

namespace hst {

inline constexpr uint32_t kDefaultLiveTimeoutMs = 30000;

// What the server's flags set for the helper: the command (--live-python,
// --live-script), the model directory and the reply timeout (--live-timeout-ms).
struct LiveOptions {
  std::string python = "python3";
  std::string script = "scripts/live_vector.py";
  std::string model = "data/model";
  uint32_t timeout_ms = kDefaultLiveTimeoutMs;
};

// One helper child process. `io_mutex` serializes exchanges and restarts;
// `enabled`, `can_restart` and `error` are guarded by `status_mutex` and never
// held across helper I/O, so /api/stats answers while a live query runs.
struct LiveClient {
  std::mutex io_mutex;
  std::mutex status_mutex;
  std::vector<std::string> argv;  // helper command, kept for a restart
  uint64_t timeout_ns = static_cast<uint64_t>(kDefaultLiveTimeoutMs) * 1000000ull;
  pid_t pid = -1;
  int to_child = -1;
  int from_child = -1;
  bool enabled = false;
  bool can_restart = false;
  std::string error;
};

void set_live_status(LiveClient* live, bool enabled, const std::string& error);

// True when a live request can be tried now: the helper is running, or it ran
// before and can be started again. Otherwise `error` says why not.
bool live_available(LiveClient* live, std::string* error);

// Builds the helper command from the index's recorded tool paths and starts
// it. A failure turns live search off and keeps `live.error` for the log,
// /api/stats and /api/search; the server still serves saved queries.
void start_live(LiveClient* live, const LiveOptions& options, const HybridIndex& index);

// Sends one normalised text to the helper and waits (up to `live->timeout_ns`)
// for its reply. A helper that exited is replaced and the text is tried once
// more; a helper that times out is killed and the next request starts a new one.
bool live_request(LiveClient* live, const std::string& text, std::string* payload,
                  std::string* error);

// Parses one helper reply: the embedding line, the tool's key block and its
// TSV rows. The reply must describe one run of ivfpq_topk against this index;
// every key and row is checked before the data reaches the search.
bool parse_live_table(const std::string& payload, const HybridIndex& index, LiveQuery* live,
                      std::string* error);

// Closes the helper's stdin and ends the child.
void shutdown_live(LiveClient* live);

// Text with newlines and tabs turned into spaces, for a one-line log value.
std::string one_line(const std::string& text);

}  // namespace hst
