#!/usr/bin/env python3
"""Build the 1,000-document fixture `make check` runs on.

The fixture is synthetic on purpose: `make check` must work on a fresh clone
with no network, no model and no 362 MB dump, and it must finish in seconds.
The generator is seeded, so the same 1,000 documents and 20 queries come out
every time.

Each document draws its words from one of 16 topics, so BM25 has real lexical
structure; each embedding is that topic's 384-dim centre plus noise, so the
vector list has real semantic structure. The two lists therefore overlap
without being identical, which is what the fusion check needs.

The output is the same four files the real pipeline produces, so
`scripts/prepare.py` and the C++ tools cannot tell the fixture from the corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIM = 384
TOPICS = 16
WORDS_PER_TOPIC = 8
# No stopwords here: a query's filler words must survive tokenization, or a
# query can end up with only topic words and fewer than 100 BM25 candidates.
FILLER = ["about", "after", "before", "between", "during", "under", "over",
          "through", "because", "while", "often", "usually", "sometimes", "again"]

# 16 topics x 8 words. A fixed bank keeps the fixture readable and the
# tokenizer's stopword list out of the vocabulary.
BANK = """
river lake water bridge valley mountain hill forest
music song band album guitar piano singer concert
football match team player goal league coach stadium
computer software program code data file system network
history war king queen empire century treaty battle
science physics chemistry biology experiment theory atom cell
school student teacher class lesson book exam study
city town street road building house village market
food bread cheese fruit apple vegetable soup kitchen
train station railway bus airport travel ticket journey
film movie actor director scene camera screen story
health doctor hospital medicine patient nurse disease body
money bank market price trade company business worker
art paint picture museum artist colour drawing gallery
weather rain snow wind cloud storm sun temperature
language word grammar sentence letter meaning speak write
""".split()
assert len(BANK) == TOPICS * WORDS_PER_TOPIC, len(BANK)


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def write_tsv(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for index, (title, text) in enumerate(rows):
            handle.write(f"{index}\t{title}\t{text}\n")


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Write the 1k-document check fixture.")
    parser.add_argument("--out", default=os.path.join(ROOT, "check"), help="output directory")
    parser.add_argument("--docs", type=int, default=1000, help="documents (default 1000)")
    parser.add_argument("--queries", type=int, default=20, help="queries (default 20)")
    parser.add_argument("--seed", type=int, default=7, help="generator seed (default 7)")
    args = parser.parse_args(argv)
    if args.docs < 100 or args.queries < 1:
        parser.error("--docs must be >= 100 and --queries >= 1")

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    topics = [BANK[i * WORDS_PER_TOPIC:(i + 1) * WORDS_PER_TOPIC] for i in range(TOPICS)]

    docs = []
    for doc in range(args.docs):
        topic = doc % TOPICS
        words = list(rng.choice(topics[topic], size=30, replace=True))
        words += list(rng.choice(FILLER, size=6, replace=True))
        rng.shuffle(words)
        title = f"{topics[topic][0].title()} {doc}"
        docs.append((title, " ".join(words)))

    queries = []
    for query in range(args.queries):
        topic = query % TOPICS
        # Topic words carry the meaning; three filler words make the query
        # match more than one topic's documents, so BM25 has at least 100
        # candidates to rank (the trace's depth) on a 1,000-document corpus.
        words = list(rng.choice(topics[topic], size=8, replace=True))
        words += list(rng.choice(FILLER, size=3, replace=True))
        rng.shuffle(words)
        title = f"{topics[topic][1].title()} query {query}"
        queries.append((title, " ".join(words)))

    # Topic centres are fixed unit vectors; a document is its centre plus
    # noise, and a query is its centre plus less noise. Both are normalised,
    # so squared L2 ranks like cosine.
    centres = rng.standard_normal((TOPICS, DIM), dtype=np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    # The noise is per dimension, so its norm grows with sqrt(384); 0.02 keeps
    # the topic centre the dominant part of the row (centre norm 1, noise norm
    # ~0.4), which is what gives the vector list a real semantic structure and
    # lets the IVF lists follow the topics.
    doc_vectors = np.empty((args.docs, DIM), dtype=np.float32)
    for doc in range(args.docs):
        topic = doc % TOPICS
        doc_vectors[doc] = centres[topic] + 0.02 * rng.standard_normal(DIM, dtype=np.float32)
    query_vectors = np.empty((args.queries, DIM), dtype=np.float32)
    for query in range(args.queries):
        topic = query % TOPICS
        query_vectors[query] = centres[topic] + 0.01 * rng.standard_normal(DIM, dtype=np.float32)
    doc_vectors /= np.linalg.norm(doc_vectors, axis=1, keepdims=True)
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)

    write_tsv(os.path.join(args.out, "docs.tsv"), docs)
    write_tsv(os.path.join(args.out, "queries.tsv"), queries)
    np.save(os.path.join(args.out, "embeddings.npy"), doc_vectors)
    np.save(os.path.join(args.out, "query_embeddings.npy"), query_vectors)
    with open(os.path.join(args.out, "small.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "generator": "scripts/make_small.py",
            "seed": args.seed,
            "documents": args.docs,
            "queries": args.queries,
            "dim": DIM,
            "topics": TOPICS,
            "note": "synthetic fixture for make check; not the measured corpus",
        }, handle, indent=2)
        handle.write("\n")
    print(f"fixture: {args.docs} docs, {args.queries} queries, dim {DIM} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
