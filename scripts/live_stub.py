#!/usr/bin/env python3
"""Offline stand-in for scripts/live_vector.py, used only by `make check`.

The 1,000-document fixture has no MiniLM model, and `make check` must run with
no network and no model. This helper speaks the same line protocol as
scripts/live_vector.py, but it embeds the text with a deterministic bag-of-
words hash into 384 dimensions (L2-normalised), writes the one-row query set
with the engine's own writer, and runs the real ivfpq_topk tool on the fixture
index. The server and the engine tool do the same work as with the real
helper; only the embedding step is replaced.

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

COLUMNS = "query\trank\tid\tadc_dist\texact_dist"
DIM = 384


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

    temp = tempfile.TemporaryDirectory(prefix="hst-stub-")
    query_vset = os.path.join(temp.name, "query.vset")

    def run(text: str):
        vectors = embed(text)
        gen_data.write_vector_set(query_vset, vectors, normalized=True)
        result = subprocess.run(
            [args.tool, "--index", args.index, "--vectors", args.vectors,
             "--queries", query_vset, "--k", str(args.k), "--nprobe", str(args.nprobe)],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError("ivfpq_topk exited %d: %s" %
                               (result.returncode, " ".join(result.stderr.split())))
        if COLUMNS not in result.stdout.splitlines():
            raise RuntimeError("ivfpq_topk did not print its column line")
        return vectors, result.stdout

    if not args.serve:
        _vectors, table = run(sys.stdin.read().strip())
        sys.stdout.write(table)
        return 0

    print("ready=1", flush=True)
    try:
        for raw in sys.stdin:
            text = raw.strip()
            try:
                if not text:
                    raise RuntimeError("the query text is empty")
                vectors, table = run(text)
                embedding = ",".join("%.9g" % float(v) for v in vectors[0].tolist())
                body = "ok=1\nembedding=" + embedding + "\n" + table
                if not body.endswith("\n"):
                    body += "\n"
                sys.stdout.write(body + ".\n")
                sys.stdout.flush()
            except Exception as exc:  # noqa: BLE001
                sys.stdout.write("ok=0\nerror=" + " ".join(str(exc).split()) + "\n.\n")
                sys.stdout.flush()
    finally:
        temp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
