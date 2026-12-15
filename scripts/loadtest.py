#!/usr/bin/env python3
"""Threaded load test against the live trace endpoint.

The script starts `hybridd` itself on an ephemeral port, warms it up, then runs
`--clients` keep-alive connections for `--requests` requests total, picking a
random query id for each request. Latency is measured client-side around one
request/response, so it includes the server's BM25 search, RRF, exact re-rank
over the saved embeddings and trace JSON. The vector list is the engine tool's
saved output (run once by `make vector`), not recomputed per request.

Peak RSS is the server's own `VmHWM` from /proc/<pid>/status, read before the
server is stopped. VmHWM is a high-water mark, so it is the peak for the whole
run and not a sample. The numbers are written to bench/load.json.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def percentile(sorted_values, fraction):
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1,
                int(fraction * len(sorted_values)))
    return sorted_values[index]


def read_status(pid: int):
    values = {}
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key in ("VmHWM", "VmRSS"):
                    values[key] = int(value.split()[0])
    except OSError:
        pass
    return values


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Threaded load test for hybridd.")
    parser.add_argument("--server", default=os.path.join(ROOT, "build/hybridd"))
    parser.add_argument("--data", default=os.path.join(ROOT, "data"))
    parser.add_argument("--threads", type=int, default=8, help="server worker threads")
    parser.add_argument("--clients", type=int, default=8, help="client connections")
    parser.add_argument("--requests", type=int, default=2000, help="total requests")
    parser.add_argument("--warmup", type=int, default=100, help="uncounted warmup requests")
    parser.add_argument("--out", default=os.path.join(ROOT, "bench/load.json"))
    args = parser.parse_args(argv)
    if args.clients < 1 or args.requests < args.clients:
        parser.error("--clients must be >= 1 and --requests >= --clients")

    with open(os.path.join(args.data, "queries.tsv"), encoding="utf-8") as handle:
        query_count = sum(1 for line in handle if line.strip())
    nprobe = None
    with open(os.path.join(args.data, "vector_top100.tsv"), encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("topk.nprobe="):
                nprobe = int(line.split("=", 1)[1])
            if line.startswith("query\t"):
                break

    server = subprocess.Popen(
        [args.server,
         "--docs", os.path.join(args.data, "docs.tsv"),
         "--queries", os.path.join(args.data, "queries.tsv"),
         "--embeddings", os.path.join(args.data, "embeddings.npy"),
         "--query-embeddings", os.path.join(args.data, "query_embeddings.npy"),
         "--vector-topk", os.path.join(args.data, "vector_top100.tsv"),
         "--groundtruth", os.path.join(args.data, "groundtruth.tsv"),
         "--traces", os.path.join(ROOT, "traces"),
         "--no-live",
         "--port", "0", "--threads", str(args.threads)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    port = None
    try:
        for line in server.stdout:
            if line.startswith("server.port="):
                port = int(line.split("=", 1)[1])
            if line.startswith("server.ready="):
                break
        if port is None:
            fail(f"the server did not start: {server.stderr.read()}")

        def one_request(connection, path):
            started = time.perf_counter()
            connection.request("GET", path)
            reply = connection.getresponse()
            body = reply.read()
            elapsed = time.perf_counter() - started
            if reply.status != 200:
                raise RuntimeError(f"HTTP {reply.status}: {body[:200]!r}")
            return elapsed

        warmup = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        for index in range(args.warmup):
            one_request(warmup, f"/api/trace?id={index % query_count}&k=10")
        warmup.close()

        latencies = []
        errors = []
        lock = threading.Lock()
        barrier = threading.Barrier(args.clients)
        per_client = args.requests // args.clients

        def client(index):
            rng = random.Random(7 + index)
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            local = []
            try:
                barrier.wait()
                for _ in range(per_client):
                    query = rng.randrange(query_count)
                    local.append(one_request(connection, f"/api/trace?id={query}&k=10"))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors.append(str(exc))
            finally:
                connection.close()
            with lock:
                latencies.extend(local)

        threads = [threading.Thread(target=client, args=(index,))
                   for index in range(args.clients)]
        started = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - started
        if errors:
            fail(f"{len(errors)} requests failed: {errors[:3]}")
        if len(latencies) != per_client * args.clients:
            fail(f"{len(latencies)} requests completed, expected {per_client * args.clients}")

        status = read_status(server.pid)
        peak_mb = status.get("VmHWM", 0) / 1024.0
        current_mb = status.get("VmRSS", 0) / 1024.0
        ordered = sorted(latencies)
        result = {
            "tool": "loadtest",
            "server": os.path.basename(args.server),
            "server_threads": args.threads,
            "clients": args.clients,
            "requests": len(latencies),
            "warmup": args.warmup,
            "queries": query_count,
            "nprobe": nprobe,
            "wall_seconds": round(wall, 3),
            "qps": round(len(latencies) / wall, 1),
            "p50_ms": round(percentile(ordered, 0.50) * 1000.0, 3),
            "p99_ms": round(percentile(ordered, 0.99) * 1000.0, 3),
            "mean_ms": round(sum(latencies) / len(latencies) * 1000.0, 3),
            "max_ms": round(ordered[-1] * 1000.0, 3),
            "peak_rss_mb": round(peak_mb, 2),
            "current_rss_mb": round(current_mb, 2),
            "errors": 0,
            "note": ("client-side latency for /api/trace (BM25 + RRF + exact re-rank + "
                     "trace JSON; vector list is the saved ivfpq_topk output); peak RSS "
                     "is the server's VmHWM"),
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")

        print(f"load: {result['requests']} requests, {args.clients} clients, "
              f"{args.threads} server threads, {result['wall_seconds']:.2f} s")
        print(f"  qps={result['qps']}")
        print(f"  p50_ms={result['p50_ms']}")
        print(f"  p99_ms={result['p99_ms']}")
        print(f"  mean_ms={result['mean_ms']}")
        print(f"  peak_rss_mb={result['peak_rss_mb']}")
        print(f"  current_rss_mb={result['current_rss_mb']}")
        print(f"wrote {args.out}")
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            code = server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            fail("the server did not stop on SIGTERM")
        if code != 0:
            fail(f"the server exited with {code}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
