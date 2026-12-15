#!/usr/bin/env python3
"""Offline stand-in for scripts/live_vector.py, used only by `make check`.

The 1,000-document fixture has no MiniLM model, and `make check` must run with
no network and no model. This helper speaks the same line protocol as
scripts/live_vector.py, but it embeds the text with a deterministic bag-of-
words hash into 384 dimensions (L2-normalised), writes the one-row query set
with the engine's own writer, and runs the real ivfpq_topk tool on the fixture
index. The server and the engine tool do the same work as with the real
helper; only the embedding step is replaced.

The protocol loop and reply format are not copied: serve() in
scripts/live_vector.py runs them for both helpers.

Texts that trigger the helper failure paths so `make check` can test them:
`stub-refuse` answers ok=0 with REFUSE_MESSAGE; `stub-hang` stops answering
until the server closes its stdin or kills it; `stub-bad-table` answers ok=1
with a non-numeric ADC field in the first row; `stub-bad-count` answers ok=1
with `topk.rows=1`, which does not match the rows.

Protocol (same as scripts/live_vector.py --serve):
  stdout: ready=1 once, then per input line
            ok=1 / embedding=<384 floats> / <tool table> / .
          or ok=0 / error=<message> / .
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import live_vector  # noqa: E402  (the shared protocol loop and line format)

COLUMNS = "query\trank\tid\tadc_dist\texact_dist"
DIM = 384
REFUSE_TEXT = "stub-refuse"
REFUSE_MESSAGE = "the stub refused this query"
HANG_TEXT = "stub-hang"
BAD_TABLE_TEXT = "stub-bad-table"
BAD_COUNT_TEXT = "stub-bad-count"


def embed(text: str) -> np.ndarray:
    """Deterministic 384-dim unit vector from the words of the text."""
    vector = np.zeros(DIM, dtype=np.float64)
    for word in text.lower().split():
        if len(word) < 2:
            continue
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % DIM
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * (1.0 + (digest[5] % 3))
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        vector[0] = 1.0
        norm = 1.0
    return (vector / norm).astype(np.float32).reshape(1, DIM)


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Offline live-vector helper for make check.")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--tool", required=True)
    parser.add_argument("--engine-repo", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--model-dir", default="")  # accepted and ignored
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--nprobe", type=int, default=8)
    args = parser.parse_args(argv)

    sys.path.insert(0, os.path.join(os.path.abspath(args.engine_repo), "scripts"))
    import gen_data  # noqa: E402  (the engine's .vset writer)

    def run(text: str):
        if text == REFUSE_TEXT:
            raise RuntimeError(REFUSE_MESSAGE)
        if text == HANG_TEXT:
            # Never answer; leave cleanly if the server closes stdin or dies.
            while sys.stdin.readline() != "":
                pass
            raise SystemExit(0)
        vectors = embed(text)
        with tempfile.TemporaryDirectory(prefix="hst-stub-") as tmp:
            query_vset = os.path.join(tmp, "query.vset")
            gen_data.write_vector_set(query_vset, vectors, normalized=True)
            result = subprocess.run(
                [args.tool, "--index", args.index, "--vectors", args.vectors,
                 "--queries", query_vset, "--k", str(args.k), "--nprobe", str(args.nprobe)],
                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError("ivfpq_topk exited %d: %s" %
                               (result.returncode,
                                live_vector.clean_message(result.stderr) or "no message"))
        lines = result.stdout.splitlines()
        if COLUMNS not in lines:
            raise RuntimeError("ivfpq_topk did not print its column line")
        if not lines[lines.index(COLUMNS) + 1:]:
            raise RuntimeError("ivfpq_topk printed no rows")
        table = result.stdout
        if text == BAD_TABLE_TEXT:
            at = lines.index(COLUMNS) + 1
            fields = lines[at].split("\t")
            fields[3] = "not-a-number"
            lines[at] = "\t".join(fields)
            table = "\n".join(lines) + "\n"
        elif text == BAD_COUNT_TEXT:
            lines = ["topk.rows=1" if line.startswith("topk.rows=") else line
                     for line in lines]
            table = "\n".join(lines) + "\n"
        return vectors, table

    if not args.serve:
        _vectors, table = run(sys.stdin.read().strip())
        sys.stdout.write(table)
        if not table.endswith("\n"):
            sys.stdout.write("\n")
        return 0

    print("ready=1", flush=True)
    return live_vector.serve(run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
