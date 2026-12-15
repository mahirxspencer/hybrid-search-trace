#!/usr/bin/env python3
"""Run disk-ivfpq's ivfpq_topk tool and save its output for the pipeline.

The engine owns the vector ranking. This script runs the tool over the query
set, checks the shape of what it prints, and keeps the bytes the C++ side
reads: the `key=value` block, the tool's column line, and the TSV rows
`query rank id adc_dist exact_dist`. It adds a few keys of its own (the tool
path, the engine repo and commit, the index path and size) so every trace can
say exactly which engine produced its vector list.

`data/vector_top100.tsv` is the result. `hybridd` and `hybrid_bench` read it
but never link the engine or re-rank a vector themselves.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMNS = "query\trank\tid\tadc_dist\texact_dist"
REQUIRED = (
    "tool", "index.ntotal", "index.dim", "index.nlist", "index.m", "index.kpq",
    "queries.ntotal", "topk.k", "topk.nprobe", "topk.effective_nprobe",
    "topk.queries", "topk.rows", "topk.min_rows_per_query", "topk.short_queries",
    "topk.scanned_vectors", "topk.total_ms",
)


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def git_head(repo: str) -> str:
    result = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Run ivfpq_topk and save its key block and TSV rows."
    )
    parser.add_argument("--tool", default=os.path.join(ROOT, "..", "disk-ivfpq", "build", "ivfpq_topk"))
    parser.add_argument("--engine-repo", default=os.path.join(ROOT, "..", "disk-ivfpq"))
    parser.add_argument("--index", required=True, help="packed index.ivfpq")
    parser.add_argument("--vectors", required=True, help="corpus vectors.vset")
    parser.add_argument("--queries", required=True, help="query vectors.vset")
    parser.add_argument("--out", required=True, help="output file (vector_top100.tsv)")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--nprobe", type=int, default=8)
    args = parser.parse_args(argv)
    if not (1 <= args.k <= 100):
        fail("--k must be in 1..100")
    if args.nprobe < 1:
        fail("--nprobe must be >= 1")
    if not os.path.isfile(args.tool) or not os.access(args.tool, os.X_OK):
        fail(f"{args.tool} is not built; run make in {args.engine_repo}")

    command = [args.tool, "--index", args.index, "--vectors", args.vectors,
               "--queries", args.queries, "--k", str(args.k), "--nprobe", str(args.nprobe)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"ivfpq_topk exited {result.returncode}: {result.stderr.strip()}")

    keys = []
    key_map = {}
    rows = []
    header = False
    for line in result.stdout.splitlines():
        if not header:
            if line == COLUMNS:
                header = True
                continue
            key, sep, value = line.partition("=")
            if not sep or not key or "\t" in key:
                fail(f"unexpected line before the table: {line!r}")
            keys.append((key, value))
            key_map[key] = value
            continue
        parts = line.split("\t")
        if len(parts) != 5:
            fail(f"a TSV row has {len(parts)} fields: {line!r}")
        rows.append(parts)
    if not header:
        fail("the tool did not print the TSV column line")
    missing = [key for key in REQUIRED if key not in key_map]
    if missing:
        fail(f"the tool did not print these keys: {missing}")
    if key_map["tool"] != "ivfpq_topk":
        fail(f"unexpected tool={key_map['tool']}")
    if key_map["topk.k"] != str(args.k) or key_map["topk.nprobe"] != str(args.nprobe):
        fail(f"the tool ran k={key_map['topk.k']} nprobe={key_map['topk.nprobe']}, "
             f"expected k={args.k} nprobe={args.nprobe}")
    if key_map["topk.rows"] != str(len(rows)):
        fail(f"topk.rows={key_map['topk.rows']} but the table holds {len(rows)} rows")

    queries = int(key_map["topk.queries"])
    if queries != int(key_map["queries.ntotal"]) or queries == 0:
        fail(f"topk.queries={queries} does not match queries.ntotal={key_map['queries.ntotal']}")
    ntotal = int(key_map["index.ntotal"])
    counts = [0] * queries
    last_adc = [None] * queries
    seen = set()
    for row in rows:
        try:
            query, rank, doc = int(row[0]), int(row[1]), int(row[2])
            adc, exact = float(row[3]), float(row[4])
        except ValueError:
            fail(f"a TSV row is not numeric: {row!r}")
        if not 0 <= query < queries:
            fail(f"query {query} is outside 0..{queries - 1}")
        counts[query] += 1
        if rank != counts[query]:
            fail(f"query {query}: rank {rank} where {counts[query]} was expected")
        if not 0 <= doc < ntotal:
            fail(f"query {query}: id {doc} is outside 0..{ntotal - 1}")
        if not (math.isfinite(adc) and math.isfinite(exact)):
            fail(f"query {query}: a non-finite distance")
        if last_adc[query] is not None and adc < last_adc[query]:
            fail(f"query {query}: ADC distance decreases at rank {rank}")
        last_adc[query] = adc
        if (query, doc) in seen:
            fail(f"query {query}: id {doc} appears twice")
        seen.add((query, doc))
    short = sum(1 for count in counts if count != args.k)
    if short != int(key_map["topk.short_queries"]):
        fail(f"topk.short_queries={key_map['topk.short_queries']} but {short} queries have "
             f"fewer than {args.k} rows")
    if min(counts) != int(key_map["topk.min_rows_per_query"]):
        fail("topk.min_rows_per_query does not match the table")
    if any(count == 0 for count in counts):
        fail("a query has no vector rows")

    commit = git_head(args.engine_repo)
    if not commit:
        fail(f"cannot read the git commit of {args.engine_repo}")
    extra = [
        ("tool.path", os.path.relpath(os.path.abspath(args.tool), ROOT)),
        ("engine.repo", os.path.relpath(os.path.abspath(args.engine_repo), ROOT)),
        ("engine.commit", commit),
        ("index.path", args.index),
        ("index.bytes", str(os.path.getsize(args.index))),
        ("vectors.path", args.vectors),
        ("queries.path", args.queries),
    ]
    skip = {"tool", "index.path", "vectors.path", "queries.path"}
    output = [("tool", key_map["tool"])] + extra + [(k, v) for k, v in keys if k not in skip]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for key, value in output:
            handle.write(f"{key}={value}\n")
        handle.write(COLUMNS + "\n")
        for row in rows:
            handle.write("\t".join(row) + "\n")

    print(f"vector: {len(rows)} rows from ivfpq_topk for {queries} queries "
          f"(k={args.k}, nprobe={args.nprobe}, topk.total_ms={key_map['topk.total_ms']}, "
          f"short_queries={short}) -> {args.out}")
    print(f"engine: {os.path.relpath(os.path.abspath(args.engine_repo), ROOT)} "
          f"at {commit[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
