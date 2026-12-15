#!/usr/bin/env python3
"""Embed one typed query and run disk-ivfpq's ivfpq_topk tool on it.

The 200 saved queries have their vector list in data/vector_top100.tsv, built
once by `make vector`. A typed query has no saved list. This script produces
one the same way, with the same pieces:

  1. embed the text with the same ONNX MiniLM model scripts/embed.py used
     (same tokenizer, mean pooling over the attention mask, L2 normalise);
  2. write a one-row query vector set with the engine's own writer
     (scripts/gen_data.py in the engine repo, like scripts/prepare.py);
  3. run ivfpq_topk on the packed index and one query vector set with the
     tool's usual flags (--k 100 --nprobe 8).

The engine owns the vector ranking. This script adds no ranking of its own; it
returns the tool's `key=value` block and TSV rows as printed, plus the
embedding so the server can compute exact distances.

Modes:
  live_vector.py --serve [options]   the line protocol build/hybridd uses:
      stdin   one query text per line
      stdout  ready=1 once, then for each text
                ok=1
                embedding=<384 comma-separated floats>
                <the tool's key=value block, column line and TSV rows>
                .
              or ok=0, error=<message>, .
  live_vector.py [options]           one text on stdin; the tool's output on
                                     stdout (no embedding line), for trying it
                                     by hand.

Options: --model-dir data/model, --tool ../disk-ivfpq/build/ivfpq_topk,
--engine-repo ../disk-ivfpq, --index data/index.ivfpq, --vectors
data/vectors.vset, --k 100, --nprobe 8, --threads 4.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import embed  # noqa: E402  (the one owner of the MiniLM text pipeline)

COLUMNS = "query\trank\tid\tadc_dist\texact_dist"
MAX_TOKENS = 128


def clean_message(message: str) -> str:
    return " ".join(str(message).split())


def embedding_line(vectors: np.ndarray) -> str:
    return "embedding=" + ",".join(f"{float(value):.9g}" for value in vectors[0].tolist())


def write_reply(ok: bool, payload: str) -> None:
    body = "ok=1\n" + payload if ok else "ok=0\nerror=" + clean_message(payload)
    sys.stdout.write(body)
    if not body.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.write(".\n")
    sys.stdout.flush()


def serve(run, on_close=None) -> int:
    """The line protocol for hybridd: one text per stdin line, one reply each.

    `run(text)` returns `(vectors, table)`: the query embedding (shape (1,
    dim)) and the tool's text. `on_close`, if given, runs when stdin ends.
    """
    try:
        for raw in sys.stdin:
            text = raw.rstrip("\r\n").strip()
            try:
                if not text:
                    raise RuntimeError("the query text is empty")
                vectors, table = run(text)
                write_reply(True, embedding_line(vectors) + "\n" + table)
            except Exception as exc:  # noqa: BLE001
                write_reply(False, str(exc))
    finally:
        if on_close is not None:
            on_close()
    return 0


class LiveVector:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        if not os.path.isfile(args.tool) or not os.access(args.tool, os.X_OK):
            raise RuntimeError(f"{args.tool} is not built; run make in {args.engine_repo} "
                               "or make engine")
        for required in (args.index, args.vectors):
            if not os.path.isfile(required):
                raise RuntimeError(f"{required} is missing; run make data first")
        model_dir = args.model_dir
        for name in ("model.onnx", "tokenizer.json"):
            if not os.path.isfile(os.path.join(model_dir, name)):
                raise RuntimeError(f"{os.path.join(model_dir, name)} is missing; "
                                   "run make data first")

        engine_scripts = os.path.join(os.path.abspath(args.engine_repo), "scripts")
        sys.path.insert(0, engine_scripts)
        import gen_data  # noqa: E402  (the engine's .vset writer)

        from tokenizers import Tokenizer
        import onnxruntime as ort

        self.gen_data = gen_data
        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            os.path.join(model_dir, "model.onnx"), options,
            providers=["CPUExecutionProvider"],
        )
        self.temp = tempfile.TemporaryDirectory(prefix="hst-live-")
        self.query_vset = os.path.join(self.temp.name, "query.vset")

    def close(self) -> None:
        self.temp.cleanup()

    def embed_text(self, text: str) -> np.ndarray:
        # embed.embed_texts prints its progress rate to stdout; swallow it so
        # stdout carries only the protocol.
        with contextlib.redirect_stdout(io.StringIO()):
            vectors, _seconds = embed.embed_texts(
                [text], self.tokenizer, self.session, batch_size=1,
                max_tokens=MAX_TOKENS)
        return vectors

    def run(self, text: str) -> "tuple[np.ndarray, str]":
        vectors = self.embed_text(text)
        if vectors.shape != (1, embed.DIM):
            raise RuntimeError(f"embedding has shape {vectors.shape}, expected (1, {embed.DIM})")
        self.gen_data.write_vector_set(self.query_vset, vectors, normalized=True)
        command = [
            self.args.tool, "--index", self.args.index, "--vectors", self.args.vectors,
            "--queries", self.query_vset, "--k", str(self.args.k),
            "--nprobe", str(self.args.nprobe),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ivfpq_topk exited {result.returncode}: "
                               f"{clean_message(result.stderr) or 'no message'}")
        table = result.stdout
        lines = table.splitlines()
        if COLUMNS not in lines:
            raise RuntimeError("ivfpq_topk did not print its column line")
        rows = lines[lines.index(COLUMNS) + 1:]
        if not rows:
            raise RuntimeError("ivfpq_topk printed no rows")
        return vectors, table


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Embed one typed query and run ivfpq_topk on it."
    )
    parser.add_argument("--serve", action="store_true", help="line protocol for hybridd")
    parser.add_argument("--model-dir", default=os.path.join(ROOT, "data", "model"))
    parser.add_argument("--tool", default=os.path.join(ROOT, "..", "disk-ivfpq", "build",
                                                      "ivfpq_topk"))
    parser.add_argument("--engine-repo", default=os.path.join(ROOT, "..", "disk-ivfpq"))
    parser.add_argument("--index", default=os.path.join(ROOT, "data", "index.ivfpq"))
    parser.add_argument("--vectors", default=os.path.join(ROOT, "data", "vectors.vset"))
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.k <= 100:
        parser.error("--k must be in 1..100")
    if args.nprobe < 1 or args.threads < 1:
        parser.error("--nprobe and --threads must be >= 1")

    if not args.serve:
        try:
            engine = LiveVector(args)
        except Exception as exc:  # noqa: BLE001
            print(f"error: {clean_message(exc)}", file=sys.stderr)
            return 2
        try:
            text = sys.stdin.read().strip()
            if not text:
                print("error: the query text is empty", file=sys.stderr)
                return 2
            _vectors, table = engine.run(text)
            sys.stdout.write(table)
            if not table.endswith("\n"):
                sys.stdout.write("\n")
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"error: {clean_message(exc)}", file=sys.stderr)
            return 2
        finally:
            engine.close()

    try:
        engine = LiveVector(args)
    except Exception as exc:  # noqa: BLE001
        print("ready=0 " + clean_message(exc), flush=True)
        return 2
    print("ready=1", flush=True)
    return serve(engine.run, engine.close)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
