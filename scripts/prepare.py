#!/usr/bin/env python3
"""Turn the text and its embeddings into the engine's files.

  vectors.vset      the corpus embeddings, in document order
  queries.vset      the query embeddings
  groundtruth.igt   exact Top-k by squared L2, for the engine's own tools
  groundtruth.tsv   the same ids as query<TAB>rank<TAB>id<TAB>dist2, read here
  manifest.json     shapes, sha256s, provenance and timings

The `.vset`/`.igt` writers and the exact scan come from disk-ivfpq's
`scripts/gen_data.py`, imported by path. That is deliberate: the ground truth
must use the same sequential FP32 accumulation as the engine's exact scan, and
reusing the engine's own writer is the only way to guarantee that without a
second implementation. The engine is not modified; this script only imports it.

The ground truth is the exact vector top-10 for every query. It is the single
reference for all three measured methods, which is what makes "BM25 alone",
"vector alone" and "RRF" comparable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.environ.get("DISK_IVFPQ", os.path.join(ROOT, "..", "disk-ivfpq"))
sys.path.insert(0, os.path.join(ENGINE, "scripts"))

import gen_data  # noqa: E402  (the engine's one owner of the .vset/.igt formats)


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: str):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                fail(f"{path}: a row has {len(parts)} fields, expected 3")
            rows.append((int(parts[0]), parts[1], parts[2]))
    if [row[0] for row in rows] != list(range(len(rows))):
        fail(f"{path}: ids are not 0..{len(rows) - 1} in order")
    return rows


def load_vectors(path: str, expected_rows: int, dim: int) -> np.ndarray:
    if not os.path.exists(path):
        fail(f"{path} is missing; run scripts/embed.py first")
    vectors = np.load(path)
    if vectors.dtype != np.float32:
        fail(f"{path} is {vectors.dtype}, expected float32")
    if vectors.ndim != 2 or vectors.shape != (expected_rows, dim):
        fail(f"{path} has shape {vectors.shape}, expected ({expected_rows}, {dim})")
    if not np.isfinite(vectors).all():
        fail(f"{path} has a non-finite value")
    worst = float(np.abs(np.linalg.norm(vectors, axis=1) - 1.0).max())
    if worst > 1e-5:
        fail(f"{path} is not L2-normalised: max |norm-1| = {worst:.2e}")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Write vectors.vset, queries.vset, groundtruth.igt and manifest.json."
    )
    parser.add_argument("--out", default=os.path.join(ROOT, "data"), help="data directory")
    parser.add_argument("--k", type=int, default=10, help="ground-truth depth (default 10)")
    parser.add_argument("--row-chunk", type=int, default=16384,
                        help="corpus rows per distance block (default 16384)")
    args = parser.parse_args(argv)
    if not 1 <= args.k <= 64:
        parser.error("--k must be in 1..64")
    if args.row_chunk < 1:
        parser.error("--row-chunk must be >= 1")

    started = time.perf_counter()
    docs = read_tsv(os.path.join(args.out, "docs.tsv"))
    queries = read_tsv(os.path.join(args.out, "queries.tsv"))
    dim = 384
    vectors = load_vectors(os.path.join(args.out, "embeddings.npy"), len(docs), dim)
    query_vectors = load_vectors(
        os.path.join(args.out, "query_embeddings.npy"), len(queries), dim
    )
    if args.k > len(docs):
        fail(f"--k {args.k} exceeds the {len(docs)} documents")

    vectors_path = os.path.join(args.out, "vectors.vset")
    queries_path = os.path.join(args.out, "queries.vset")
    gt_path = os.path.join(args.out, "groundtruth.igt")
    gen_data.write_vector_set(vectors_path, vectors, normalized=True)
    gen_data.write_vector_set(queries_path, query_vectors, normalized=True)

    print(f"ground truth: exact Top-{args.k} for {len(queries)} queries x "
          f"{len(docs)} rows (row chunk {args.row_chunk}) ...")
    sys.stdout.flush()
    stage = time.perf_counter()
    corpus = np.memmap(vectors_path, dtype="<f4", mode="r", offset=64,
                       shape=(len(docs), dim))
    gt_ids, gt_dists = gen_data.exact_topk(corpus, query_vectors, args.k,
                                           row_chunk=args.row_chunk)
    del corpus
    gt_seconds = time.perf_counter() - stage
    gen_data.write_ground_truth(gt_path, gt_ids, gt_dists, dim)
    gt_tsv_path = os.path.join(args.out, "groundtruth.tsv")
    with open(gt_tsv_path, "w", encoding="utf-8", newline="\n") as handle:
        for query_id in range(len(queries)):
            for rank in range(args.k):
                handle.write(f"{query_id}\t{rank + 1}\t{int(gt_ids[query_id, rank])}\t"
                             f"{float(gt_dists[query_id, rank]):.9g}\n")
    ordered = np.all((gt_dists[:, 1:] > gt_dists[:, :-1]) |
                     ((gt_dists[:, 1:] == gt_dists[:, :-1]) &
                      (gt_ids[:, 1:] > gt_ids[:, :-1])))
    if not ordered:
        fail("the ground truth is not ordered by (dist2, id)")

    files = {}
    for path in (vectors_path, queries_path, gt_path, gt_tsv_path):
        files[os.path.basename(path)] = {
            "bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
        }

    def optional(name):
        path = os.path.join(args.out, name)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    commit = ""
    git = subprocess.run(["git", "-C", ENGINE, "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    if git.returncode == 0:
        commit = git.stdout.strip()

    manifest = {
        "format_version": 1,
        "generator": "scripts/prepare.py",
        "dim": dim,
        "documents": len(docs),
        "queries": len(queries),
        "k": args.k,
        "metric": "squared L2 on L2-normalised rows (cosine ranking)",
        "groundtruth": {
            "arithmetic": "sequential FP32 cumsum over the dimension, as the C++ scan",
            "row_chunk": args.row_chunk,
            "seconds": round(gt_seconds, 2),
        },
        "files": files,
        "source": optional("fetch.json"),
        "embeddings": optional("embed.json"),
        "engine": {
            "name": "disk-ivfpq",
            "path": os.path.abspath(ENGINE),
            "commit": commit,
            "index": "index.ivfpq",
            "built_by": "make in the engine repo; tools index_train, index_pack, ivfpq_topk",
        },
        "timing_seconds": {"total": round(time.perf_counter() - started, 2)},
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(f"prepared: {len(docs):,} x {dim} vectors, {len(queries)} queries, "
          f"exact Top-{args.k} in {gt_seconds:.1f} s")
    for name, info in files.items():
        print(f"  {name:>16}  {info['bytes']:>12,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
