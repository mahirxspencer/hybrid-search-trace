#!/usr/bin/env python3
"""Compute 384-dim MiniLM embeddings once and save them next to the text.

  data/embeddings.npy         (documents, 384) float32, L2-normalised
  data/query_embeddings.npy   (queries, 384)   float32, L2-normalised
  data/embed.json             model revision, file sha256s, shape, timing

The model is `sentence-transformers/all-MiniLM-L6-v2` exported to ONNX and
pinned by commit. The pipeline is the model card's: WordPiece tokenizer, mean
pool over the attention mask, then L2 normalise. MiniLM is an encoder, not a
generative model, so the pooled vector is a deterministic function of the
tokens; the script fixes the batch size, the thread count and the maximum token
length, and records all three in embed.json.

Documents are embedded as `title. text`; queries as their sentence alone. Both
sides then see the same text the reader sees in the viewer.

The ONNX files are downloaded once into data/model and verified against the
sha256 values printed in embed.json on the first run. Nothing else is needed
at search time: the C++ index only reads the resulting vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "model.onnx": {
        "sha256": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        "url": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/onnx/model.onnx",
    },
    "tokenizer.json": {
        "sha256": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "url": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/tokenizer.json",
    },
}
DIM = 384


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_model(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    for name, spec in MODEL_FILES.items():
        path = os.path.join(model_dir, name)
        if os.path.exists(path) and sha256_file(path) == spec["sha256"]:
            print(f"model: {name} present and verified")
            continue
        print(f"model: downloading {name} from {MODEL_REPO}@{MODEL_REVISION[:8]}")
        partial = path + ".part"
        with urllib.request.urlopen(spec["url"], timeout=180) as response, open(
            partial, "wb"
        ) as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        os.replace(partial, path)
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            fail(f"{name} has sha256 {digest}, the pin says {spec['sha256']}")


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


def embed_texts(texts, tokenizer, session, batch_size: int, max_tokens: int):
    if tokenizer.truncation is None:
        tokenizer.enable_truncation(max_length=max_tokens)
    tokenizer.enable_padding()
    out = np.empty((len(texts), DIM), dtype=np.float32)
    started = time.perf_counter()
    input_names = {item.name for item in session.get_inputs()}
    # Batch by length, not by row order: a batch is padded to its longest
    # member, and the corpus has documents from 80 to 320 characters. Sorting
    # first cuts the padding, and the results are scattered back to row order.
    # The sort is stable on (length, row), so the batch composition is fixed.
    order = sorted(range(len(texts)), key=lambda row: (len(texts[row]), row))
    for start in range(0, len(texts), batch_size):
        rows = order[start:start + batch_size]
        batch = [texts[row] for row in rows]
        encodings = tokenizer.encode_batch(batch)
        length = max(len(encoding.ids) for encoding in encodings)
        input_ids = np.zeros((len(batch), length), dtype=np.int64)
        attention = np.zeros((len(batch), length), dtype=np.int64)
        types = np.zeros((len(batch), length), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            n = len(encoding.ids)
            input_ids[row, :n] = encoding.ids
            attention[row, :n] = encoding.attention_mask
            types[row, :n] = encoding.type_ids
        feeds = {"input_ids": input_ids, "attention_mask": attention,
                 "token_type_ids": types}
        feeds = {key: value for key, value in feeds.items() if key in input_names}
        hidden = session.run(None, feeds)[0]
        mask = attention[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1)
        counts = np.maximum(mask.sum(axis=1), 1.0)
        pooled = pooled / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / np.maximum(norms, 1e-12)
        out[rows] = pooled.astype(np.float32)
        done = min(start + batch_size, len(texts))
        rate = done / max(time.perf_counter() - started, 1e-9)
        print(f"\r  {done:,} / {len(texts):,} ({rate:,.0f}/s)", end="", flush=True)
    print()
    elapsed = time.perf_counter() - started
    if not np.isfinite(out).all():
        fail("an embedding is not finite")
    worst = float(np.abs(np.linalg.norm(out, axis=1) - 1.0).max())
    if worst > 1e-5:
        fail(f"an embedding is not unit length: max error {worst:.2e}")
    return out, elapsed


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Embed the corpus and queries with all-MiniLM-L6-v2 (ONNX)."
    )
    parser.add_argument("--out", default=os.path.join(ROOT, "data"), help="data directory")
    parser.add_argument("--batch", type=int, default=64, help="texts per forward pass")
    parser.add_argument("--threads", type=int, default=4, help="ONNX intra-op threads")
    parser.add_argument("--max-tokens", type=int, default=128, help="tokenizer truncation")
    parser.add_argument("--force", action="store_true", help="recompute existing embeddings")
    args = parser.parse_args(argv)
    if args.batch < 1 or args.threads < 1 or not 8 <= args.max_tokens <= 512:
        parser.error("--batch/--threads must be >= 1 and --max-tokens in 8..512")

    import onnxruntime as ort
    from tokenizers import Tokenizer

    docs_path = os.path.join(args.out, "docs.tsv")
    queries_path = os.path.join(args.out, "queries.tsv")
    embeddings_path = os.path.join(args.out, "embeddings.npy")
    query_embeddings_path = os.path.join(args.out, "query_embeddings.npy")
    for path in (docs_path, queries_path):
        if not os.path.exists(path):
            fail(f"{path} is missing; run scripts/fetch_corpus.py first")
    if not args.force and all(
        os.path.exists(p) for p in (embeddings_path, query_embeddings_path)
    ):
        print("embeddings: both .npy files exist; pass --force to recompute")
        return 0

    model_dir = os.path.join(args.out, "model")
    ensure_model(model_dir)
    tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        os.path.join(model_dir, "model.onnx"), options,
        providers=["CPUExecutionProvider"],
    )

    docs = read_tsv(docs_path)
    queries = read_tsv(queries_path)
    print(f"corpus: {len(docs):,} docs, {len(queries)} queries, dim {DIM}")
    started = time.perf_counter()
    doc_texts = [f"{title}. {text}" for _id, title, text in docs]
    doc_vectors, doc_seconds = embed_texts(
        doc_texts, tokenizer, session, args.batch, args.max_tokens
    )
    query_texts = [text for _id, _title, text in queries]
    query_vectors, query_seconds = embed_texts(
        query_texts, tokenizer, session, args.batch, args.max_tokens
    )
    np.save(embeddings_path, doc_vectors)
    np.save(query_embeddings_path, query_vectors)

    stats = {
        "model": {
            "name": MODEL_REPO,
            "revision": MODEL_REVISION,
            "files": {name: {"sha256": spec["sha256"]} for name, spec in MODEL_FILES.items()},
            "dim": DIM,
            "pooling": "mean over the attention mask, then L2 normalise",
            "max_tokens": args.max_tokens,
            "batch": args.batch,
            "onnx_threads": args.threads,
            "runtime": f"onnxruntime {ort.__version__}",
        },
        "documents": {
            "count": int(doc_vectors.shape[0]),
            "file": "embeddings.npy",
            "sha256": sha256_file(embeddings_path),
        },
        "queries": {
            "count": int(query_vectors.shape[0]),
            "file": "query_embeddings.npy",
            "sha256": sha256_file(query_embeddings_path),
        },
        "seconds": {
            "documents": round(doc_seconds, 2),
            "queries": round(query_seconds, 2),
            "total": round(time.perf_counter() - started, 2),
        },
        "throughput_docs_per_s": round(len(docs) / max(doc_seconds, 1e-9), 1),
    }
    with open(os.path.join(args.out, "embed.json"), "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
        handle.write("\n")
    print(
        f"embeddings: {doc_vectors.shape[0]:,} x {DIM} in {doc_seconds:.1f} s "
        f"({stats['throughput_docs_per_s']:,.0f} docs/s), "
        f"{query_vectors.shape[0]} queries in {query_seconds:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
