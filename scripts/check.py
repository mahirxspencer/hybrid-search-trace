#!/usr/bin/env python3
"""The 1k-document acceptance: `make check`.

The engine tool ranks the vector list; scripts/vector_topk.py saves its TSV;
this project's C++ adds BM25, RRF, the exact re-rank and the trace. The check
rebuilds the same steps independently in Python from the text, the embeddings
and the saved tool output, and does not trust the C++ side:

  - vector_top100.tsv: header keys, ranks, ADC order, ids, exact distances
    against numpy, and the engine commit against the engine repo;
  - BM25: tokenizer, postings, idf, length normalisation, top-10 order, and
    every candidate's exact distance and term table;
  - the vector list: every trace row equals the tool row (rank, id, ADC, exact);
  - RRF: every fused document's two terms, score, fused order and fused set;
  - the re-rank: the fused list sorted by exact distance, the top-k final ids,
    the ground truth against numpy, and gt_rank;
  - bench.json: every recall recomputed from the traces, and the tool timing;
  - the server: /, /healthz, /api/queries, /api/stats, /api/trace, byte identity
    with the benchmark's file, and 40 concurrent requests;
  - the live path: /api/search through the offline helper scripts/live_stub.py,
    where the trace's BM25, RRF, re-rank, exact top-10 and fresh ivfpq_topk
    rows are recomputed from the same deterministic embedding, plus its k=3,
    bad-request, invalid UTF-8 and 400-byte boundary answers; a query the
    helper refuses (ok=0) answers 502 and leaves the helper usable; a killed
    helper is restarted by the next request; a helper that stops answering is
    killed at --live-timeout-ms and the next request starts a new one; a
    helper that cannot start leaves live: false with the reason and /api/search
    503; and a second server with --no-live;
  - ivfpq_topk: run again on 3 queries, 300 rows, ascending (ADC, id), exact
    distances against numpy, and the same rows as the saved file.

The BM25 stopword list and tokenizer are duplicated here on purpose: this is
the independent implementation the C++ one is checked against.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "if", "in", "into",
    "is", "it", "its", "of", "on", "or", "our", "she", "so", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "you", "your",
}
K1 = 1.2
B = 0.75
RRF_K = 60.0
DEPTH = 100
NPROBE = 8
TOOL_K = 100
FINAL_K = 10
WORD = re.compile(r"[a-z0-9]+")
COLUMNS = "query\trank\tid\tadc_dist\texact_dist"


def fail(message: str) -> "NoReturn":
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def tokenize(text: str):
    return [word for word in WORD.findall(text.lower())
            if len(word) >= 2 and word not in STOPWORDS]


def read_tsv(path: str):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line:
                parts = line.split("\t")
                rows.append((int(parts[0]), parts[1], parts[2]))
    return rows


def build_bm25(docs):
    postings = {}
    lengths = []
    for doc, text in enumerate(docs):
        tokens = tokenize(text)
        lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, {})[doc] = tf
    return postings, lengths


def bm25_scores(query, postings, lengths):
    n = len(lengths)
    average = sum(lengths) / n
    scores = {}
    for term in set(tokenize(query)):
        plist = postings.get(term)
        if not plist:
            continue
        df = len(plist)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for doc, tf in plist.items():
            norm = 1.0 - B + B * lengths[doc] / average
            scores[doc] = scores.get(doc, 0.0) + idf * tf * (K1 + 1.0) / (
                tf + K1 * norm)
    return scores


def top(scores, k):
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def exact_all(embeddings, query):
    diff = embeddings - query
    return np.cumsum(diff * diff, axis=1, dtype=np.float32)[:, -1]


def exact_for(embeddings, query, ids):
    order = np.array(sorted(ids), dtype=np.int64)
    diff = embeddings[order] - query
    d2 = np.cumsum(diff * diff, axis=1, dtype=np.float32)[:, -1]
    return {int(doc): float(value) for doc, value in zip(order, d2)}


def exact_topk(embeddings, query, k):
    order = np.argsort(exact_all(embeddings, query), kind="stable")[:k]
    return [int(doc) for doc in order]


def http_get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as reply:
        return reply.status, reply.read()


def http_error_status(port, path, timeout=30):
    """Returns (status, body) for a request the server is expected to reject."""
    try:
        return http_get(port, path, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def start_server(base_args, extra_args):
    """Starts the server with `--port 0`; returns (process, port)."""
    proc = subprocess.Popen(base_args + extra_args, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    port = None
    for line in proc.stdout:
        if line.startswith("server.port="):
            port = int(line.split("=", 1)[1])
        if line.startswith("server.ready="):
            break
    if port is None:
        proc.kill()
        fail(f"the server did not report a port: {proc.stderr.read()}")
    return proc, port


def stop_server(proc) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        fail("the server did not stop on SIGTERM")
    if code != 0:
        fail(f"the server exited with {code}")


def helper_pids(server_pid):
    """Pids of a server's live helper children, across all its threads.

    A helper forked by a worker thread is a child of that thread, not of the
    main thread, so read the children file of every task.
    """
    pids = []
    task_dir = f"/proc/{server_pid}/task"
    try:
        tasks = os.listdir(task_dir)
    except OSError:
        return pids
    for task in tasks:
        try:
            with open(f"{task_dir}/{task}/children", encoding="utf-8") as handle:
                pids.extend(int(pid) for pid in handle.read().split())
        except OSError:
            continue
    return sorted(pids)


def git_head(repo: str) -> str:
    result = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def parse_tool_output(text: str):
    """Split ivfpq_topk stdout into its key block and TSV rows."""
    keys = {}
    rows = []
    header = False
    for line in text.splitlines():
        if not header:
            if line == COLUMNS:
                header = True
                continue
            key, sep, value = line.partition("=")
            if not sep:
                fail(f"unexpected ivfpq_topk line: {line!r}")
            keys[key] = value
            continue
        parts = line.split("\t")
        if len(parts) != 5:
            fail(f"bad ivfpq_topk row: {line!r}")
        rows.append((int(parts[0]), int(parts[1]), int(parts[2]),
                     float(parts[3]), float(parts[4])))
    if not header:
        fail("ivfpq_topk did not print its column line")
    return keys, rows


def read_vector_topk(path: str, query_count: int, doc_count: int):
    keys = {}
    lists = [[] for _ in range(query_count)]
    header = False
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if not line:
                continue
            if not header:
                if line == COLUMNS:
                    header = True
                    continue
                key, sep, value = line.partition("=")
                if not sep:
                    fail(f"{path}: unexpected line before the table: {line!r}")
                keys[key] = value
                continue
            parts = line.split("\t")
            if len(parts) != 5:
                fail(f"{path}: bad TSV row: {line!r}")
            lists[int(parts[0])].append((int(parts[1]), int(parts[2]),
                                         float(parts[3]), float(parts[4])))
    if not header:
        fail(f"{path} has no TSV column line")
    return keys, lists


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Run the 1k-document acceptance.")
    parser.add_argument("--data", default="check", help="fixture directory")
    parser.add_argument("--server", default="build/hybridd", help="server binary")
    parser.add_argument("--topk", default=os.path.join(ROOT, "..", "disk-ivfpq",
                                                       "build", "ivfpq_topk"),
                        help="ivfpq_topk binary")
    parser.add_argument("--engine", default=os.path.join(ROOT, "..", "disk-ivfpq"),
                        help="disk-ivfpq checkout")
    args = parser.parse_args(argv)

    data = args.data
    docs = read_tsv(os.path.join(data, "docs.tsv"))
    queries = read_tsv(os.path.join(data, "queries.tsv"))
    embeddings = np.load(os.path.join(data, "embeddings.npy"))
    query_embeddings = np.load(os.path.join(data, "query_embeddings.npy"))
    if embeddings.shape != (len(docs), 384):
        fail(f"embeddings shape {embeddings.shape} does not match {len(docs)} docs")
    if query_embeddings.shape != (len(queries), 384):
        fail(f"query embeddings shape {query_embeddings.shape} does not match")
    query_count = len(queries)

    # --- the saved ivfpq_topk output ----------------------------------------
    tool_path = os.path.join(data, "vector_top100.tsv")
    keys, tool_lists = read_vector_topk(tool_path, query_count, len(docs))
    required = ["tool", "index.ntotal", "index.dim", "index.nlist", "index.m",
                "index.kpq", "topk.k", "topk.nprobe", "topk.queries", "topk.rows",
                "topk.min_rows_per_query", "topk.short_queries", "topk.scanned_vectors",
                "topk.total_ms", "engine.commit", "engine.repo", "tool.path",
                "index.bytes", "queries.ntotal"]
    missing = [key for key in required if key not in keys]
    if missing:
        fail(f"{tool_path} is missing keys: {missing}")
    if keys["tool"] != "ivfpq_topk":
        fail(f"{tool_path}: tool={keys['tool']}")
    if keys["topk.k"] != str(TOOL_K) or keys["topk.nprobe"] != str(NPROBE):
        fail(f"{tool_path}: k={keys['topk.k']} nprobe={keys['topk.nprobe']}, "
             f"expected k={TOOL_K} nprobe={NPROBE}")
    if keys["topk.queries"] != str(query_count) or keys["queries.ntotal"] != str(query_count):
        fail(f"{tool_path}: query count mismatch")
    if keys["index.ntotal"] != str(len(docs)) or keys["index.dim"] != "384":
        fail(f"{tool_path}: index shape does not match the corpus")
    if keys["index.bytes"] != str(os.path.getsize(os.path.join(data, "index.ivfpq"))):
        fail(f"{tool_path}: index.bytes does not match index.ivfpq")
    engine_head = git_head(args.engine)
    if not engine_head or keys["engine.commit"] != engine_head:
        fail(f"{tool_path}: engine.commit={keys['engine.commit']} but {args.engine} "
             f"is at {engine_head or 'unknown'}")
    if not os.path.exists(os.path.join(ROOT, keys["tool.path"])):
        fail(f"{tool_path}: tool.path does not exist")
    if not os.path.isdir(os.path.join(ROOT, keys["engine.repo"])):
        fail(f"{tool_path}: engine.repo does not exist")

    total_rows = 0
    short_queries = 0
    for query_id, rows in enumerate(tool_lists):
        if not rows:
            fail(f"{tool_path}: query {query_id} has no rows")
        if len(rows) > TOOL_K:
            fail(f"{tool_path}: query {query_id} has {len(rows)} rows, more than {TOOL_K}")
        if len(rows) < TOOL_K:
            short_queries += 1
        ids = [row[1] for row in rows]
        if len(set(ids)) != len(ids):
            fail(f"{tool_path}: query {query_id} has a repeated id")
        for position, (rank, doc, adc, _exact) in enumerate(rows, start=1):
            if rank != position:
                fail(f"{tool_path}: query {query_id} rank {rank} at position {position}")
            if not 0 <= doc < len(docs):
                fail(f"{tool_path}: query {query_id} id {doc} is out of range")
            if position > 1 and adc < rows[position - 2][2]:
                fail(f"{tool_path}: query {query_id} ADC distance decreases")
        exact = exact_all(embeddings[ids], query_embeddings[query_id])
        worst = max(abs(float(e) - row[3]) for e, row in zip(exact, rows))
        if worst > 2e-6:
            fail(f"{tool_path}: query {query_id} exact distance error {worst:.2e}")
        total_rows += len(rows)
    if keys["topk.rows"] != str(total_rows):
        fail(f"{tool_path}: topk.rows={keys['topk.rows']} but {total_rows} rows were read")
    if keys["topk.short_queries"] != str(short_queries):
        fail(f"{tool_path}: topk.short_queries={keys['topk.short_queries']} but {short_queries}")
    if keys["topk.min_rows_per_query"] != str(min(len(rows) for rows in tool_lists)):
        fail(f"{tool_path}: topk.min_rows_per_query mismatch")
    if not float(keys["topk.total_ms"]) > 0.0:
        fail(f"{tool_path}: topk.total_ms is not positive")
    print(f"vector tool: {total_rows} rows, k={TOOL_K}, nprobe={NPROBE}, "
          f"engine {engine_head[:7]}, ADC ascending, exact distances match")

    # --- the traces ---------------------------------------------------------
    trace_dir = os.path.join(data, "traces")
    names = sorted(name for name in os.listdir(trace_dir) if name.startswith("q"))
    if len(names) != query_count:
        fail(f"{len(names)} trace files for {len(queries)} queries")
    traces = []
    for index, name in enumerate(names):
        with open(os.path.join(trace_dir, name), encoding="utf-8") as handle:
            trace = json.load(handle)
        if trace["format"] != "hybrid-search-trace/1":
            fail(f"{name} has format {trace['format']}")
        if trace["query"]["id"] != index:
            fail(f"{name} holds query {trace['query']['id']}")
        params = trace["params"]
        if (params["k"] != FINAL_K or params["depth"] != DEPTH or
                params["nprobe"] != NPROBE or abs(params["rrf_k"] - RRF_K) > 1e-9):
            fail(f"{name} has params {params}")
        engine = trace["engine"]
        if (engine["commit"] != keys["engine.commit"] or
                engine["topk_k"] != TOOL_K or engine["nprobe"] != NPROBE or
                engine["rows"] != total_rows or engine["dim"] != 384):
            fail(f"{name} engine block does not match the saved tool output")
        if len(trace["bm25"]["hits"]) < FINAL_K or len(trace["bm25"]["hits"]) > DEPTH:
            fail(f"{name} has {len(trace['bm25']['hits'])} BM25 candidates")
        if len(trace["vector"]["hits"]) != len(tool_lists[index]):
            fail(f"{name} has {len(trace['vector']['hits'])} vector rows, the tool "
                 f"printed {len(tool_lists[index])}")
        fused_count = len(trace["rrf"]["hits"])
        if not DEPTH <= fused_count <= 2 * DEPTH:
            fail(f"{name} has {fused_count} fused rows")
        if len(trace["rerank"]["hits"]) != fused_count:
            fail(f"{name} rerank has {len(trace['rerank']['hits'])} rows, "
                 f"fused has {fused_count}")
        if len(trace["final"]) != FINAL_K:
            fail(f"{name} final has {len(trace['final'])} ids, expected {FINAL_K}")
        traces.append(trace)
    print(f"traces: {len(traces)} files, both lists, fused order and re-ranked order")

    postings, lengths = build_bm25([f"{title}. {text}" for _id, title, text in docs])
    worst_bm25 = 0.0
    worst_rrf = 0.0
    worst_exact = 0.0
    worst_rerank = 0.0
    for query_id, trace in enumerate(traces):
        query = queries[query_id]
        query_vector = query_embeddings[query_id]

        # BM25: top-10 order and scores, then every candidate's exact distance
        # and term table.
        scores = bm25_scores(query[2], postings, lengths)
        reference = top(scores, FINAL_K)
        bm25_hits = trace["bm25"]["hits"]
        if [hit["doc"] for hit in bm25_hits[:FINAL_K]] != [doc for doc, _ in reference]:
            fail(f"query {query_id}: BM25 top-10 differs")
        for hit, (_doc, score) in zip(bm25_hits[:FINAL_K], reference):
            worst_bm25 = max(worst_bm25, abs(hit["score"] - score))
        if worst_bm25 > 2e-6:
            fail(f"query {query_id}: BM25 score error {worst_bm25:.2e}")
        for position, hit in enumerate(bm25_hits, start=1):
            if hit["rank"] != position:
                fail(f"query {query_id}: BM25 rank {hit['rank']} at {position}")
            for part in hit["terms"]:
                term = part["term"]
                if postings.get(term, {}).get(hit["doc"], 0) != part["tf"]:
                    fail(f"query {query_id}: BM25 row {hit['doc']} has tf "
                         f"{part['tf']} for {term}")
                if len(postings.get(term, {})) != part["df"]:
                    fail(f"query {query_id}: BM25 row {hit['doc']} has df "
                         f"{part['df']} for {term}")
            contributions = sum(part["contribution"] for part in hit["terms"])
            if abs(contributions - hit["score"]) > 2e-5:
                fail(f"query {query_id}: BM25 row {hit['doc']} terms do not sum to the score")
        if any(bm25_hits[i]["score"] < bm25_hits[i + 1]["score"] for i in range(len(bm25_hits) - 1)):
            fail(f"query {query_id}: BM25 hits are not ordered by score")

        # Vector list equals the tool's rows for this query.
        vector_hits = trace["vector"]["hits"]
        for position, (hit, row) in enumerate(zip(vector_hits, tool_lists[query_id]), start=1):
            rank, doc, adc, exact = row
            if hit["rank"] != rank or hit["doc"] != doc or hit["rank"] != position:
                fail(f"query {query_id}: vector row {position} differs from ivfpq_topk")
            if abs(hit["adc"] - adc) > 2e-6 or abs(hit["exact"] - exact) > 2e-6:
                fail(f"query {query_id}: vector row {position} distances differ from ivfpq_topk")

        # Exact distances for every document any list mentions.
        involved = ({hit["doc"] for hit in bm25_hits} |
                    {hit["doc"] for hit in vector_hits} |
                    {hit["doc"] for hit in trace["rrf"]["hits"]} |
                    {hit["doc"] for hit in trace["rerank"]["hits"]})
        exact = exact_for(embeddings, query_vector, involved)
        for hit in bm25_hits:
            worst_exact = max(worst_exact, abs(exact[hit["doc"]] - hit["exact"]))
        for hit in vector_hits:
            worst_exact = max(worst_exact, abs(exact[hit["doc"]] - hit["exact"]))
        for hit in trace["rrf"]["hits"]:
            worst_exact = max(worst_exact, abs(exact[hit["doc"]] - hit["exact"]))

        # RRF: terms, scores and the full fused order.
        fused = {}
        for position, hit in enumerate(bm25_hits, start=1):
            entry = fused.setdefault(hit["doc"], {"bm25": (position, hit["score"]), "vector": None})
            entry["bm25"] = (position, hit["score"])
        for position, hit in enumerate(vector_hits, start=1):
            entry = fused.setdefault(hit["doc"], {"bm25": None, "vector": None})
            entry["vector"] = (position, hit["adc"])
        rrf_reference = []
        for doc, entry in fused.items():
            score = 0.0
            bm25_term = 0.0
            vector_term = 0.0
            if entry["bm25"] is not None:
                bm25_term = 1.0 / (RRF_K + entry["bm25"][0])
                score += bm25_term
            if entry["vector"] is not None:
                vector_term = 1.0 / (RRF_K + entry["vector"][0])
                score += vector_term
            rrf_reference.append((-score, doc, entry, bm25_term, vector_term, score))
        rrf_reference.sort(key=lambda item: (item[0], item[1]))
        rrf_hits = trace["rrf"]["hits"]
        if [hit["doc"] for hit in rrf_hits] != [item[1] for item in rrf_reference]:
            fail(f"query {query_id}: fused order differs from the RRF reference")
        if trace["rrf"]["k"] != RRF_K:
            fail(f"query {query_id}: rrf.k is {trace['rrf']['k']}")
        for position, (hit, item) in enumerate(zip(rrf_hits, rrf_reference), start=1):
            _neg, doc, entry, bm25_term, vector_term, score = item
            if hit["rank"] != position:
                fail(f"query {query_id}: fused rank {hit['rank']} at {position}")
            worst_rrf = max(worst_rrf, abs(hit["score"] - score))
            if abs(hit["score"] - (bm25_term + vector_term)) > 2e-6:
                fail(f"query {query_id}: fused row {doc} terms do not sum to the score")
            if entry["bm25"] is None:
                if hit["bm25"] is not None:
                    fail(f"query {query_id}: doc {doc} has a BM25 term but no BM25 rank")
            else:
                if (hit["bm25"] is None or hit["bm25"]["rank"] != entry["bm25"][0] or
                        abs(hit["bm25"]["term"] - bm25_term) > 1e-6):
                    fail(f"query {query_id}: doc {doc} BM25 term is wrong")
            if entry["vector"] is None:
                if hit["vector"] is not None:
                    fail(f"query {query_id}: doc {doc} has a vector term but no vector rank")
            else:
                if (hit["vector"] is None or hit["vector"]["rank"] != entry["vector"][0] or
                        abs(hit["vector"]["term"] - vector_term) > 1e-6):
                    fail(f"query {query_id}: doc {doc} vector term is wrong")
        if worst_rrf > 2e-6:
            fail(f"query {query_id}: RRF score error {worst_rrf:.2e}")
        if trace["ground_truth"] != exact_topk(embeddings, query_vector, FINAL_K):
            fail(f"query {query_id}: ground_truth differs from the exact vector top-10")

        # The exact re-rank: the fused list sorted by (exact distance, doc).
        rerank = trace["rerank"]["hits"]
        rrf_position = {hit["doc"]: position for position, hit in enumerate(rrf_hits, start=1)}
        rrf_score_by_doc = {hit["doc"]: hit["score"] for hit in rrf_hits}
        truth = trace["ground_truth"]
        expected_order = sorted(rrf_position, key=lambda doc: (exact[doc], doc))
        if [hit["doc"] for hit in rerank] != expected_order:
            fail(f"query {query_id}: re-ranked order differs from exact-distance order")
        for position, hit in enumerate(rerank, start=1):
            doc = hit["doc"]
            if hit["rank"] != position:
                fail(f"query {query_id}: re-rank rank {hit['rank']} at {position}")
            worst_rerank = max(worst_rerank, abs(exact[doc] - hit["exact"]))
            if hit["gt_rank"] != (truth.index(doc) + 1 if doc in truth else 0):
                fail(f"query {query_id}: doc {doc} gt_rank is wrong")
            if hit["rrf_rank"] != rrf_position[doc]:
                fail(f"query {query_id}: doc {doc} rrf_rank is wrong")
            if abs(hit["rrf_score"] - rrf_score_by_doc[doc]) > 2e-6:
                fail(f"query {query_id}: doc {doc} rrf_score is wrong")
            rrf_row = rrf_hits[rrf_position[doc] - 1]
            parts = 0.0
            for side in ("bm25", "vector"):
                want = rrf_row[side]
                got = hit.get(side)
                if (want is None) != (got is None):
                    fail(f"query {query_id}: doc {doc} re-rank row {side} term is wrong")
                if want is not None:
                    if (got["rank"] != want["rank"] or
                            abs(got["term"] - want["term"]) > 1e-6):
                        fail(f"query {query_id}: doc {doc} re-rank row {side} term is wrong")
                    parts += got["term"]
            if abs(parts - hit["rrf_score"]) > 2e-6:
                fail(f"query {query_id}: doc {doc} re-rank terms do not sum to rrf_score")
        if trace["final"] != [hit["doc"] for hit in rerank[:FINAL_K]]:
            fail(f"query {query_id}: final ids are not the first {FINAL_K} re-ranked ids")
        if worst_exact > 2e-6:
            fail(f"query {query_id}: exact distance error {worst_exact:.2e}")
        if worst_rerank > 2e-6:
            fail(f"query {query_id}: re-rank exact distance error {worst_rerank:.2e}")
    print(f"bm25: top-10 ids and scores match (max error {worst_bm25:.2e}); every "
          f"candidate's exact distance and term table match")
    print(f"rrf: every fused row's score, both terms and the order match "
          f"(max error {worst_rrf:.2e})")
    print("rerank: every fused document is ordered by (exact distance, id); the top "
          f"10 is the final list (max error {worst_rerank:.2e})")
    print("ground truth: every trace matches the exact vector top-10")

    # --- bench.json: recalls from the traces, tool timing --------------------
    with open(os.path.join(data, "bench.json"), encoding="utf-8") as handle:
        bench = json.load(handle)
    if (bench["queries"] != query_count or bench["k"] != FINAL_K or
            bench["depth"] != DEPTH or bench["nprobe"] != NPROBE or
            abs(bench["rrf_k"] - RRF_K) > 1e-9 or bench["engine"]["commit"] != engine_head):
        fail("bench.json params do not match the traces")
    if abs(bench["methods"]["vector"]["total_ms"] - float(keys["topk.total_ms"])) > 1e-6:
        fail("bench.json vector total_ms does not match the tool's topk.total_ms")
    for method, key in (("bm25", "bm25"), ("vector", "vector"), ("rrf", "rrf"),
                        ("rerank", "rerank")):
        hits = 0
        for query_id, trace in enumerate(traces):
            truth = set(trace["ground_truth"])
            ids = [hit["doc"] for hit in trace[key]["hits"][:FINAL_K]]
            hits += sum(1 for doc in ids if doc in truth)
        recall = hits / (query_count * FINAL_K)
        reported = bench["methods"][method]["recall_at_k"]
        if abs(recall - reported) > 1e-6:
            fail(f"{method} recall {reported} != recomputed {recall}")
        print(f"recall@{FINAL_K}: {method} {recall:.3f} (bench.json agrees)")
    if bench["methods"]["vector"]["recall_at_k"] < 0.3:
        fail("the vector list is below 0.3 recall on the fixture")
    if bench["methods"]["rrf"]["recall_at_k"] < 0.3:
        fail("the fused list is below 0.3 recall on the fixture")
    if bench["methods"]["rerank"]["recall_at_k"] < 0.3:
        fail("the re-ranked list is below 0.3 recall on the fixture")
    vector_qps = bench["methods"]["vector"]["qps"]
    expected_qps = query_count / (float(keys["topk.total_ms"]) / 1000.0)
    if abs(vector_qps - expected_qps) > 0.02 * expected_qps:
        fail(f"vector qps {vector_qps} does not match queries / topk.total_ms ({expected_qps})")

    # --- the server ---------------------------------------------------------
    server_base = [
        args.server,
        "--docs", os.path.join(data, "docs.tsv"),
        "--queries", os.path.join(data, "queries.tsv"),
        "--embeddings", os.path.join(data, "embeddings.npy"),
        "--query-embeddings", os.path.join(data, "query_embeddings.npy"),
        "--vector-topk", os.path.join(data, "vector_top100.tsv"),
        "--groundtruth", os.path.join(data, "groundtruth.tsv"),
        "--traces", trace_dir,
        "--port", "0", "--threads", "4",
    ]
    server, port = start_server(
        server_base, ["--live-script", os.path.join(ROOT, "scripts", "live_stub.py")])
    try:
        status, body = http_get(port, "/healthz")
        if status != 200 or body.strip() != b"ok":
            fail("healthz did not answer ok")
        status, body = http_get(port, "/")
        if status != 200 or b"Hybrid search trace" not in body:
            fail("the viewer page is not served")
        status, body = http_get(port, "/api/queries")
        if status != 200 or len(json.loads(body)) != query_count:
            fail("api/queries does not list every query")
        status, body = http_get(port, "/api/stats")
        stats = json.loads(body)
        if (status != 200 or stats["docs"] != len(docs) or stats["nprobe"] != NPROBE or
                stats["engine_commit"] != engine_head or stats.get("live") is not True):
            fail("api/stats does not match the corpus and engine, or live search is off")
        status, body = http_get(port, "/api/trace?id=0&k=10")
        if status != 200:
            fail("api/trace did not answer 200")
        with open(os.path.join(trace_dir, "q0000.json"), "rb") as handle:
            file_bytes = handle.read()
        if body != file_bytes:
            fail("the live trace differs from traces/q0000.json")
        status, body = http_get(port, "/traces/q0000.json")
        if status != 200 or body != file_bytes:
            fail("the written trace file is not served byte for byte")
        status, body = http_get(port, "/api/trace?id=0&k=3")
        if status != 200:
            fail("api/trace with k=3 did not answer 200")
        full = json.loads(file_bytes)
        small = json.loads(body)
        if (small["params"]["k"] != 3 or small["final"] != full["final"][:3] or
                small["rrf"]["hits"] != full["rrf"]["hits"] or
                small["rerank"]["hits"] != full["rerank"]["hits"]):
            fail("api/trace with k=3 did not keep the lists and cut final to 3")
        print("server: /, /healthz, /api/queries, /api/stats, the written trace file, "
              "a byte-identical live trace and k=3")

        errors = []

        def client():
            for _ in range(10):
                try:
                    code, payload = http_get(port, "/api/trace?id=3&k=10")
                    if code != 200 or b'"rerank"' not in payload:
                        errors.append(code)
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc))

        threads = [threading.Thread(target=client) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            fail(f"concurrent requests failed: {errors[:3]}")
        print("server: 40 concurrent requests answered 200")

        # --- a live typed query, through the offline helper ----------------
        stub_path = os.path.join(ROOT, "scripts", "live_stub.py")
        stub_spec = importlib.util.spec_from_file_location("hst_live_stub", stub_path)
        stub = importlib.util.module_from_spec(stub_spec)
        stub_spec.loader.exec_module(stub)
        live_text = " ".join(docs[7][2].split()[:6])
        status, body = http_get(port, "/api/search?q=" + urllib.parse.quote(live_text))
        if status != 200:
            fail(f"api/search did not answer 200: {status} {body[:200]!r}")
        live = json.loads(body)
        if (live["format"] != "hybrid-search-trace/1" or live["query"].get("id") is not None or
                live["query"].get("live") is not True or live["query"]["text"] != live_text or
                live["query"]["title"] != "Live query"):
            fail("the live trace's query block is wrong")
        if live["query"]["terms"] != tokenize(live_text):
            fail("the live trace's query terms are wrong")
        if (live["params"]["k"] != FINAL_K or live["params"]["depth"] != DEPTH or
                live["params"]["nprobe"] != NPROBE or abs(live["params"]["rrf_k"] - RRF_K) > 1e-9):
            fail("the live trace's params are wrong")
        live_embedding = stub.embed(live_text)[0].astype(np.float32)
        if live["ground_truth"] != exact_topk(embeddings, live_embedding, FINAL_K):
            fail("the live trace's ground truth differs from the exact top-10")

        engine_scripts = os.path.join(os.path.abspath(args.engine), "scripts")
        if engine_scripts not in sys.path:
            sys.path.insert(0, engine_scripts)
        import gen_data  # noqa: E402  (the engine's .vset writer, as in prepare.py)

        with tempfile.TemporaryDirectory(prefix="hst-check-live-") as tmp:
            query_vset = os.path.join(tmp, "query.vset")
            gen_data.write_vector_set(query_vset, live_embedding.reshape(1, 384), normalized=True)
            fresh = subprocess.run(
                [args.topk, "--index", os.path.join(data, "index.ivfpq"),
                 "--vectors", os.path.join(data, "vectors.vset"), "--queries", query_vset,
                 "--k", str(TOOL_K), "--nprobe", str(NPROBE)], capture_output=True, text=True)
        if fresh.returncode != 0:
            fail(f"ivfpq_topk failed on the live query vector: {fresh.stderr}")
        fresh_keys, fresh_rows = parse_tool_output(fresh.stdout)
        vector_hits = live["vector"]["hits"]
        if (len(vector_hits) == 0 or len(vector_hits) != len(fresh_rows) or
                live["engine"]["queries"] != 1 or live["engine"]["rows"] != len(vector_hits) or
                live["engine"]["topk_k"] != TOOL_K or live["engine"]["nprobe"] != NPROBE or
                not live["engine"]["total_ms"] > 0.0 or
                live["engine"]["scanned_vectors"] != int(fresh_keys["topk.scanned_vectors"]) or
                live["engine"]["min_rows_per_query"] != int(fresh_keys["topk.min_rows_per_query"]) or
                live["engine"]["short_queries"] != int(fresh_keys["topk.short_queries"])):
            fail("the live trace's engine block does not describe the fresh tool run")
        for position, (hit, row) in enumerate(zip(vector_hits, fresh_rows), start=1):
            qid, rank, doc, adc, exact = row
            if qid != 0 or hit["rank"] != rank or hit["rank"] != position or hit["doc"] != doc:
                fail(f"live vector row {position} differs from the fresh ivfpq_topk run")
            if abs(hit["adc"] - adc) > 2e-6 or abs(hit["exact"] - exact) > 2e-6:
                fail(f"live vector row {position} distances differ from the fresh ivfpq_topk run")

        # BM25 on the typed text: the whole list and its scores.
        live_scores = bm25_scores(live_text, postings, lengths)
        live_bm25 = live["bm25"]["hits"]
        live_reference = top(live_scores, DEPTH)
        if [hit["doc"] for hit in live_bm25] != [doc for doc, _ in live_reference]:
            fail("the live BM25 list differs from the reference")
        for hit, (_doc, score) in zip(live_bm25, live_reference):
            if abs(hit["score"] - score) > 2e-6:
                fail(f"live BM25 row {hit['doc']} has a wrong score")

        # RRF and the exact re-rank of the live trace.
        live_fused = {}
        for position, hit in enumerate(live_bm25, start=1):
            live_fused.setdefault(hit["doc"], {"bm25": None, "vector": None})["bm25"] = (
                position, hit["score"])
        for position, hit in enumerate(vector_hits, start=1):
            live_fused.setdefault(hit["doc"], {"bm25": None, "vector": None})["vector"] = (
                position, hit["adc"])
        live_rrf_reference = []
        for doc, entry in live_fused.items():
            score = 0.0
            terms = {}
            if entry["bm25"] is not None:
                terms["bm25"] = 1.0 / (RRF_K + entry["bm25"][0])
                score += terms["bm25"]
            if entry["vector"] is not None:
                terms["vector"] = 1.0 / (RRF_K + entry["vector"][0])
                score += terms["vector"]
            live_rrf_reference.append((-score, doc, terms, score))
        live_rrf_reference.sort(key=lambda item: (item[0], item[1]))
        live_rrf = live["rrf"]["hits"]
        if [hit["doc"] for hit in live_rrf] != [item[1] for item in live_rrf_reference]:
            fail("the live fused order differs from the RRF reference")
        for position, (hit, item) in enumerate(zip(live_rrf, live_rrf_reference), start=1):
            _neg, doc, terms, score = item
            if hit["rank"] != position or abs(hit["score"] - score) > 2e-6:
                fail(f"live fused row {doc} has a wrong rank or score")
            for side in ("bm25", "vector"):
                want = terms.get(side)
                got = hit[side]
                if (want is None) != (got is None):
                    fail(f"live fused row {doc} {side} term is wrong")
                if want is not None and (got["rank"] != live_fused[doc][side][0] or
                                         abs(got["term"] - want) > 1e-6):
                    fail(f"live fused row {doc} {side} term is wrong")
        live_exact = exact_for(embeddings, live_embedding, set(live_fused))
        live_rerank = live["rerank"]["hits"]
        if [hit["doc"] for hit in live_rerank] != sorted(
                live_fused, key=lambda doc: (live_exact[doc], doc)):
            fail("the live re-ranked order differs from the exact-distance order")
        live_truth = live["ground_truth"]
        for position, hit in enumerate(live_rerank, start=1):
            doc = hit["doc"]
            if hit["rank"] != position or abs(hit["exact"] - live_exact[doc]) > 2e-6:
                fail(f"live re-rank row {doc} has a wrong rank or exact distance")
            if hit["gt_rank"] != (live_truth.index(doc) + 1 if doc in live_truth else 0):
                fail(f"live re-rank row {doc} has a wrong gt_rank")
            rrf_row = live_rrf[hit["rrf_rank"] - 1]
            if rrf_row["doc"] != doc or abs(hit["rrf_score"] - rrf_row["score"]) > 2e-6:
                fail(f"live re-rank row {doc} has a wrong rrf_rank or rrf_score")
            parts = 0.0
            for side in ("bm25", "vector"):
                want = rrf_row[side]
                got = hit[side]
                if (want is None) != (got is None):
                    fail(f"live re-rank row {doc} {side} term is wrong")
                if want is not None:
                    if got["rank"] != want["rank"] or abs(got["term"] - want["term"]) > 1e-6:
                        fail(f"live re-rank row {doc} {side} term is wrong")
                    parts += got["term"]
            if abs(parts - hit["rrf_score"]) > 2e-6:
                fail(f"live re-rank row {doc} terms do not sum to rrf_score")
        if live["final"] != [hit["doc"] for hit in live_rerank[:FINAL_K]]:
            fail("the live final ids are not the first 10 re-ranked ids")

        # k=3 cuts final only; a missing, empty or badly encoded q is rejected.
        status, body = http_get(port, "/api/search?k=3&q=" + urllib.parse.quote(live_text))
        small_live = json.loads(body)
        if (status != 200 or small_live["params"]["k"] != 3 or
                small_live["final"] != live["final"][:3] or
                small_live["rrf"]["hits"] != live["rrf"]["hits"] or
                small_live["rerank"]["hits"] != live["rerank"]["hits"]):
            fail("api/search with k=3 did not keep the lists and cut final to 3")
        for path in ("/api/search", "/api/search?q=", "/api/search?q=%20%20",
                     "/api/search?q=%ZZ", "/api/search?q=abc&k=0", "/api/search?q=abc&k=101"):
            code, payload = http_error_status(port, path)
            if code != 400 or b'"error"' not in payload:
                fail(f"{path} answered {code}, expected 400 with an error message")

        # The 400-byte cap cuts on a code point boundary; bad UTF-8 is 400.
        long_text = "a" * 399 + "\u00e9"
        status, body = http_get(port, "/api/search?q=" + urllib.parse.quote(long_text))
        if status != 200 or json.loads(body)["query"]["text"] != "a" * 399:
            fail("api/search did not cut a 401-byte query at the 400-byte UTF-8 boundary")
        for path in ("/api/search?q=%FF%FE", "/api/search?q=%C3",
                     "/api/search?q=%C0%AF", "/api/search?q=%ED%A0%80"):
            code, payload = http_error_status(port, path)
            if code != 400 or b"UTF-8" not in payload:
                fail(f"{path} answered {code}, expected 400 for invalid UTF-8")
        print("server: live typed query matched BM25, RRF, re-rank, exact top-10 and "
              "the fresh tool rows; bad requests answered 400; 401 bytes cut to 399; "
              "invalid UTF-8 answered 400")

        # A helper that refuses one query (ok=0): 502 with its message, and
        # the same helper stays usable for the next query.
        helper_pid = helper_pids(server.pid)
        if len(helper_pid) != 1:
            fail(f"expected one live helper child, found {helper_pid!r}")
        code, payload = http_error_status(
            port, "/api/search?q=" + urllib.parse.quote(stub.REFUSE_TEXT))
        if (code != 502 or b'"error"' not in payload or
                stub.REFUSE_MESSAGE.encode() not in payload):
            fail(f"a refusing helper answered {code} {payload[:200]!r}, expected 502 "
                 f"with the helper's message")
        if helper_pids(server.pid) != helper_pid:
            fail("a helper that refused one query was replaced or closed")
        status, body = http_get(port, "/api/stats")
        refused_stats = json.loads(body)
        if refused_stats.get("live") is not True or refused_stats.get("live_error") != "":
            fail("api/stats does not report live search on after a refused query")
        status, body = http_get(port, "/api/search?q=" + urllib.parse.quote(live_text))
        if status != 200 or json.loads(body)["final"] != live["final"]:
            fail("api/search failed after the helper refused one query")
        print("server: a helper that refused one query (ok=0) answered 502 with its "
              "message, stayed alive, and served the next query")

        # A helper that dies is started again by the next live request.
        os.kill(helper_pid[0], signal.SIGKILL)
        time.sleep(0.3)
        status, body = http_get(port, "/api/search?q=" + urllib.parse.quote(live_text))
        if status != 200:
            fail(f"api/search after the helper was killed answered {status}: {body[:200]!r}")
        again = json.loads(body)
        if again["final"] != live["final"] or again["query"]["text"] != live_text:
            fail("api/search after the helper was killed differs from the first live trace")
        if len(helper_pids(server.pid)) != 1:
            fail("a killed live helper was not replaced by one new helper")
        status, body = http_get(port, "/api/stats")
        if json.loads(body).get("live") is not True:
            fail("api/stats reports live search off after the helper restarted")
        print("server: a killed live helper was started again by the next request")
    finally:
        stop_server(server)

    # A second server with --no-live: saved traces work, live search is 503.
    off_server, off_port = start_server(server_base, ["--no-live"])
    try:
        status, body = http_get(off_port, "/api/trace?id=0&k=10")
        if status != 200 or body != file_bytes:
            fail("--no-live server did not serve the same saved trace")
        status, body = http_get(off_port, "/api/stats")
        off_stats = json.loads(body)
        if off_stats.get("live") is not False or "no-live" not in off_stats.get("live_error", ""):
            fail("--no-live server reports live or live_error wrongly")
        code, payload = http_error_status(off_port, "/api/search?q=abc")
        if code != 503 or b'"error"' not in payload:
            fail(f"--no-live /api/search answered {code}, expected 503 with an error message")
        print("server: --no-live serves saved traces and answers 503 for live search")
    finally:
        stop_server(off_server)

    # A helper that stops answering: a live query answers 502 after
    # --live-timeout-ms, the helper is killed, and the next request starts a
    # new helper.
    hang_server, hang_port = start_server(
        server_base, ["--live-script", os.path.join(ROOT, "scripts", "live_stub.py"),
                      "--live-timeout-ms", "300"])
    try:
        hung = helper_pids(hang_server.pid)
        if len(hung) != 1:
            fail(f"timeout server: expected one helper child, found {hung!r}")
        started = time.monotonic()
        try:
            code, payload = http_error_status(
                hang_port, "/api/search?q=" + urllib.parse.quote(stub.HANG_TEXT), timeout=10)
        except (TimeoutError, urllib.error.URLError) as exc:
            fail(f"a silent helper did not get a 502 within 10 s: {exc}")
        elapsed = time.monotonic() - started
        if code != 502 or b"timed out" not in payload:
            fail(f"a silent helper answered {code} {payload[:200]!r}, expected 502 with "
                 f"a timeout error")
        if elapsed < 0.25 or elapsed > 10.0:
            fail(f"a 300 ms live timeout answered after {elapsed:.2f} s")
        if helper_pids(hang_server.pid):
            fail("a helper that timed out was not killed")
        status, body = http_get(hang_port, "/api/stats")
        if json.loads(body).get("live") is not True:
            fail("api/stats reports live search off after a timeout, before the retry")
        status, body = http_get(hang_port, "/api/search?q=" + urllib.parse.quote(live_text))
        if status != 200:
            fail(f"api/search after a helper timeout answered {status}: {body[:200]!r}")
        if json.loads(body)["final"] != live["final"]:
            fail("api/search after a helper timeout differs from the first live trace")
        if len(helper_pids(hang_server.pid)) != 1:
            fail("a helper that timed out was not replaced on the next request")
        print(f"server: a silent helper answered 502 after {elapsed * 1000:.0f} ms "
              "(a 300 ms timeout), was killed, and the next request started a new helper")
    finally:
        stop_server(hang_server)

    # A helper that cannot start: saved traces work, /api/stats reports
    # live: false with the reason, and live search answers 503 with that reason.
    dead_server, dead_port = start_server(
        server_base, ["--live-script", os.path.join(ROOT, "scripts", "no_such_helper.py")])
    try:
        status, body = http_get(dead_port, "/api/stats")
        dead_stats = json.loads(body)
        dead_error = dead_stats.get("live_error", "")
        if status != 200 or dead_stats.get("live") is not False or not dead_error:
            fail("a server whose helper cannot start does not report live: false with a reason")
        status, body = http_get(dead_port, "/api/trace?id=0&k=10")
        if status != 200 or body != file_bytes:
            fail("a server whose helper cannot start did not serve the saved trace")
        code, payload = http_error_status(dead_port, "/api/search?q=abc")
        if code != 503 or dead_error.encode() not in payload:
            fail(f"a server whose helper cannot start answered {code} for /api/search, "
                 f"expected 503 with live_error")
        print("server: a helper that cannot start reports live: false with the reason, "
              "serves saved traces, and answers 503 for live search with the reason")
    finally:
        stop_server(dead_server)

    # --- ivfpq_topk itself, re-run on 3 queries -----------------------------
    result = subprocess.run(
        [args.topk, "--index", os.path.join(data, "index.ivfpq"),
         "--queries", os.path.join(data, "queries.vset"),
         "--vectors", os.path.join(data, "vectors.vset"),
         "--k", str(TOOL_K), "--nprobe", str(NPROBE), "--limit-queries", "3"],
        capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"ivfpq_topk failed: {result.stderr}")
    topk_keys, rows = parse_tool_output(result.stdout)
    if len(rows) != 3 * TOOL_K:
        fail(f"ivfpq_topk printed {len(rows)} rows, expected {3 * TOOL_K}")
    if topk_keys.get("topk.k") != str(TOOL_K) or topk_keys.get("topk.nprobe") != str(NPROBE):
        fail(f"ivfpq_topk keys are wrong: {topk_keys.get('topk.k')}, "
             f"{topk_keys.get('topk.nprobe')}")
    for query in range(3):
        block = [row for row in rows if row[0] == query]
        if [row[1] for row in block] != list(range(1, TOOL_K + 1)):
            fail(f"ivfpq_topk query {query}: ranks are not 1..{TOOL_K}")
        if len({row[2] for row in block}) != TOOL_K:
            fail(f"ivfpq_topk query {query}: an id repeats")
        order = sorted(range(TOOL_K), key=lambda i: (block[i][3], block[i][2]))
        if order != list(range(TOOL_K)):
            fail(f"ivfpq_topk query {query}: rows are not ordered by (adc, id)")
        ids = np.array([row[2] for row in block], dtype=np.int64)
        exact = np.cumsum((embeddings[ids] - query_embeddings[query]) ** 2,
                          axis=1, dtype=np.float32)[:, -1]
        if np.abs(exact - np.array([row[4] for row in block])).max() > 2e-6:
            fail(f"ivfpq_topk query {query}: exact distances do not match numpy")
        saved = tool_lists[query]
        if ([(row[2], row[3], row[4]) for row in block] !=
                [(row[1], row[2], row[3]) for row in saved]):
            fail(f"ivfpq_topk query {query}: a fresh run differs from {tool_path}")
    print(f"ivfpq_topk: {len(rows)} rows on 3 queries, ascending (ADC, id), exact "
          "distances match, same rows as the saved file")

    print("PASS: make check")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
