# hybrid-search-trace

One query, two rankings, one fused ranking. BM25 and an IVF-PQ vector list over
150,000 Simple English Wikipedia articles are fused with reciprocal rank fusion
(RRF, k = 60), the fused list is re-ranked by exact distance, and every query
writes one JSON trace that shows the two input lists, each fused document's RRF
score and its two terms, the fused order and the re-ranked order. `make serve`
opens a one-page viewer that reads those traces and has a search box for a
typed query: the server embeds the text with the same MiniLM model, runs
`ivfpq_topk` for it, and sends the result through the same BM25, RRF and
exact re-rank path.

The vector side is the engine [`disk-ivfpq`](../disk-ivfpq) at commit
`a8dcccab9f219b1bdc49e1bccf6ac5c07474df33` (`a8dccca`), used as a tool
dependency only. `make engine` runs the engine's own `make`; this project
builds the index with its `index_train` and `index_pack` tools, takes the
vector list from its `ivfpq_topk` tool, and links no engine source into its
own binaries. The engine is not forked, copied or modified.

## Quick start

```sh
make data     # fetch, extract, embed, prepare, train, pack, vector top-100
make bench    # Recall@10 and latency for the three orders; writes traces/
make serve    # http://127.0.0.1:8080 (viewer; type a query for live search)
make load     # 8 clients, p50/p99, server peak RSS
make check    # 1k-document acceptance; no network, no model, no dump
```

`make data` needs the pinned dump (362 MB) and downloads it once into
`data/raw/`. The build needs Linux or WSL2 with `g++` (C++20, AVX2), GNU make
4.3 or newer, Python 3 with `numpy` and `onnxruntime`, about 1.5 GB of disk
and 1 GB of RAM. The numbers below are from WSL2 Ubuntu 22.04 on an
i5-1135G7 (4 cores / 8 threads, 7.8 GB RAM).

## Data

One public corpus, one pinned file:

| | |
|---|---|
| source | `simplewiki-20261201-pages-articles.xml.bz2` |
| bytes | 362,253,974 |
| sha256 | `64be068bb8894bfbfce3bd386d0b90788a5c823a0ad130503f927b83997f7b78` |
| documents | 150,000 (first eligible pages in dump order) |
| queries | 200 (the next eligible pages, held out) |
| words | 4,521,227, mean 30.14 per document |
| filter | main namespace, not a redirect, at least 12 words |
| text | the lead, at most 2 sentences and 320 characters |

`scripts/fetch_corpus.py` cleans the wikitext with a small fixed rule set
(comments, refs, tables, templates, file/category links, HTML tags) and stops
at the first 150,000 articles that pass the filter. The output is
deterministic: same dump, same bytes, no sampling and no shuffling.

The embeddings come from `sentence-transformers/all-MiniLM-L6-v2` in ONNX
form, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
(`model.onnx` sha256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`,
`tokenizer.json` sha256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`).
`scripts/embed.py` uses mean pooling and L2 normalisation, writes 384 float32
values per row, and batches documents by length so the padding stays small.
`data/embeddings.npy` and `data/query_embeddings.npy` sit next to the text.

`scripts/prepare.py` writes the engine's `.vset` files, the exact Top-10
ground truth (`groundtruth.igt` and a plain `groundtruth.tsv`), and the
manifest. It imports the writer and the exact scan from the engine's
`scripts/gen_data.py`, so the reference uses the same sequential FP32
accumulation as the engine's scan. The corpus, the model, the embeddings and
the built index are all under `data/` and are not in git.

## Method

**BM25** is own code (`src/bm25.cpp`), with no search library. The index is an
in-memory dictionary of posting lists with run-length term frequencies, built
in one pass over the tokenised documents. `k1 = 1.2`, `b = 0.75`, idf is the
positive Robertson form `log(1 + (N - df + 0.5) / (df + 0.5))`. The tokeniser
lowercases ASCII and keeps runs of `[a-z0-9]` of length at least 2. A short
stopword list removes function words. A term that appears twice in the query
contributes once: the trace still shows the repeated token, so the difference
is visible. Depth is 100.

**The vector list** is the engine's IVF-PQ ADC search, taken from the tool's
TSV output. `make vector` runs:

```sh
../disk-ivfpq/build/ivfpq_topk --index data/index.ivfpq \
  --vectors data/vectors.vset --queries data/queries.vset --k 100 --nprobe 8
```

`ivfpq_topk` prints `query rank id adc_dist exact_dist` rows plus the
`topk.*` key block. `scripts/vector_topk.py` checks that output and saves the
key block and rows as `data/vector_top100.tsv` (adding the engine commit,
repo, tool path and index size). The C++ side reads that file; it never
re-ranks a vector itself. The index has 512 lists, 48 subquantisers of 8 bits
and 256 centroids, built by `index_train` (`--nlist 512 --m 48 --kpq 256
--iterations 10 --pq-iterations 8 --seed 7`) and packed by `index_pack`.

**RRF** fuses the full two lists with `k = 60`:

```
score(d) = sum over lists L that contain d of 1 / (60 + rank_L(d))
```

Ranks are 1-based and come from the lists as printed. Ties break by document
id. The fused order holds the whole union (up to 200 documents), not a
pre-truncated top 10.

**Exact re-rank** sorts the fused list by exact squared L2 distance, ties by
document id. The distance is accumulated sequentially in FP32 from
`embeddings.npy`, the same arithmetic as the exact scan, and it agrees with the
tool's own `exact_dist` column to within one float32 ULP. The first 10
documents of this re-ranked order are the final result.

**Live query** (typed in the viewer) goes through the same four steps. A helper
process (`scripts/live_vector.py`), started with the server and shared by the
workers under a mutex, embeds the text with the same ONNX MiniLM pipeline as
`scripts/embed.py` (WordPiece, mean pooling over the attention mask, L2
normalise), writes a one-row query vector set with the engine's own writer
(`gen_data.write_vector_set`), and runs:

```sh
../disk-ivfpq/build/ivfpq_topk --index data/index.ivfpq \
  --vectors data/vectors.vset --queries <one-row query.vset> --k 100 --nprobe 8
```

It returns the tool's `key=value` block, its rows and the 384-float embedding
to the server. The server checks every key and row (same index, k and nprobe,
ranks, ascending ADC, no repeated id), computes the exact vector top-10 of the
whole corpus for that embedding in C++, and runs `search_live`: BM25 on the
typed text, RRF over the two lists, exact re-rank. The trace has the same
format, with `query.id` null, `query.live` true and `query.title` "Live
query"; its `engine` block describes that one tool run (`queries` 1, `rows`
100, its own `topk.total_ms`, `scanned_vectors`, ...). The embedding is
deterministic: a live query with the text of saved query 0 reproduces
`query_embeddings.npy[0]` exactly and gives the same ground truth, BM25 list,
vector list, fused order, re-ranked order and final ids as
`traces/q0000.json`.

The server accepts at most 400 bytes of UTF-8 text per live query. It replaces
control characters with spaces, collapses spaces, cuts the text on a code
point boundary at 400 bytes, and answers 400 for text that is not valid UTF-8
or has a bad `%` escape. One helper serves one live query at a time. A live
query that gets no reply from the helper within 30 s answers 502 and kills the
helper; `--live-timeout-ms` changes that limit. If the helper exits or was
killed, the next request starts it again. If the helper answers a query with
an error (`ok=0`), `/api/search` answers 502 with the helper's message and the
helper stays usable. If the helper cannot start when the server starts,
`/api/stats` reports `live: false` with `live_error` and `/api/search` answers
503 with that reason.

## The trace

`make bench` writes `traces/q0000.json` … `traces/q0199.json` and
`traces/index.json`; the server serves the same bytes from
`/api/trace?id=N`. One file holds:

| key | contents |
|---|---|
| `query` | id (`null`, with `live: true`, for a typed live query), title, raw text, tokenised terms |
| `params` | `k`, `depth`, `nprobe`, `rrf_k`, `bm25_k1`, `bm25_b` |
| `corpus` | documents, vocabulary, mean indexed tokens |
| `engine` | engine name, repo, commit, tool, paths, dim, nlist/m/kpq, ntotal, index bytes, the tool's `topk.*` keys and `topk.total_ms` (on a live trace: that one tool run) |
| `ground_truth` | the exact vector top-10 ids |
| `bm25.hits` | rank, doc, title, BM25 score, exact squared distance, term contributions |
| `vector.hits` | rank, doc, title, ADC squared distance, exact squared distance (the tool's rows) |
| `rrf.hits` | fused rank, doc, title, RRF score, `bm25` and `vector` rank plus the two `1/(60+rank)` terms (null when absent), exact distance, `gt_rank` |
| `rerank.hits` | re-ranked position, doc, title, exact distance, `gt_rank`, `rrf_rank`, `rrf_score`, and the `bm25` and `vector` rank plus term (null when absent) |
| `final` | the ids of the first `k` documents of the re-ranked order |

Every BM25 candidate carries its exact distance and its term table (`tf`,
`df`, `idf`, `contribution`); every vector row carries ADC and exact distance.
`gt_rank` is the document's rank in the exact vector top-10, or 0 when absent.
Every row of both orders carries its RRF score and its two terms, so the
re-ranked order can be read on its own.

The viewer reads the written `traces/qNNNN.json` file when it exists and falls
back to the live `/api/trace` otherwise; the server serves `/traces/<file>` as
well, and the live trace is byte-identical to the file. The page shows four
columns (BM25, IVF-PQ, fused RRF, exact re-rank) and, for a selected document,
the RRF arithmetic, the BM25 term table, the ADC distance versus the exact
distance, and its position in both orders.

The search box at the top of the sidebar calls `/api/search?q=TEXT` and shows
the live trace in the same columns, with the wall time and how many exact
top-10 ids the final list holds. If the helper cannot start (for example
`data/model` is missing), the server still serves the saved queries, reports
`live: false` with the reason in `live_error`, and the page disables the box. `--no-live`
turns the helper off; the load test uses it so it measures the saved-query
path only.

## Measured

All numbers below are from this machine. `make bench` ran 200 queries at depth
100, `nprobe = 8`, best of 3 passes over a warm page cache. The BM25 pass times
`Bm25Index::search`; the RRF and re-rank rows time one full pass of
`HybridIndex::search` (BM25 + fusion + exact re-rank over the union);
the vector row is the engine tool's own `topk.total_ms` from the saved run
(200 queries, ADC search plus the exact distance of each retained row), so it
has a mean but no per-query percentiles.

| order | Recall@10 | QPS | p50 ms | p99 ms | mean ms |
|---|---:|---:|---:|---:|---:|
| BM25 top-100 | 0.1555 | 2,712 | 0.349 | 1.142 | 0.369 |
| IVF-PQ top-100 (`ivfpq_topk`) | 0.5565 | 4,222 | — | — | 0.237 |
| RRF fused order | 0.3550 | 1,796 | 0.519 | 1.503 | 0.557 |
| Exact re-rank (final) | 0.8145 | 1,796 | 0.519 | 1.503 | 0.557 |

Recall@10 is measured against the exact vector top-10. The index is 17,674,240
bytes for 230,400,000 bytes of FP32 vectors (13.99x), with 512 lists, 48
subquantisers, 256 centroids, 150,000 rows, 157,590 terms and 20.0 indexed
tokens per document. QPS moves between runs on this host: across four runs
BM25 measured 1,475 to 2,814 QPS and the full pass 1,796 to 1,880 QPS.

The three orders tell the story:

- The vector list at `nprobe = 8` reaches 0.5565 Recall@10; its 100 rows print
  both ADC and exact distance, so the quantisation gap is visible per row.
- RRF's own order is 0.3550, below the vector list. A document both lists rank
  moderately (say BM25 58 and vector 49) earns `1/118 + 1/109 = 0.0176`, more
  than a document the vector list ranks 2nd but BM25 does not return
  (`1/62 = 0.0161`). With a lexical list this weak, that promotion costs more
  than it gains. This is the classical unweighted RRF result; the trace shows
  the terms for every row.
- Exact re-rank of the fused list reaches 0.8145. The union of the two top-100
  lists contains 81.45% of the exact top-10, and sorting the whole union by
  exact distance puts every one of those in the final top 10. In this pipeline
  fusion selects the candidates and exact distance orders them; the final
  recall is the union's ceiling, not RRF's own top-10.

`make load` sends 2,000 trace requests from 8 keep-alive clients to 8 server
threads, picking a random query per request:

| QPS | p50 ms | p99 ms | max ms | peak RSS MB |
|---:|---:|---:|---:|---:|
| 1,024 | 7.050 | 17.433 | 33.951 | 321.34 |

That is the full `/api/trace` path: BM25 over 150,000 documents, RRF, exact
re-rank over the union (about 200 documents per query), and the roughly 110 KB
JSON trace (both 100-row lists, the fused order and the re-ranked order). The
vector list is the saved `ivfpq_topk` output and is not recomputed per request;
the engine tool's own time is the 47.4 ms in the table above. Peak RSS is the
server's `VmHWM` and includes the 230 MB embeddings. The run uses `--no-live`.
The p99 is one run and moves between runs: across runs on this machine it was
17.4, 18.0 and 29.0 ms.

A live query (`/api/search?q=...`) took 1.1 to 1.8 s of wall time in most timed
runs once the server was warm, and 4.1 s for the first live query after start.
Some warm runs took 3.1 to 3.4 s on a busy host, and the first query after the
helper was killed took 2.9 to 4.2 s because a new helper loads the model. The
tool's own search loop is 0.3 to 1.0 ms (`engine.total_ms` in the trace); most
of the wall time is the helper: embedding the text takes about 16 ms, and each
`ivfpq_topk` process start takes about 1 s warm (2.0 s cold) because it reads
the 17.7 MB packed index and the vector set. The helper loads the model once
when the server starts (about 1 s to ready). The server's own part is BM25,
RRF, the exact re-rank and the exact top-10 scan over 150,000 rows. For
example, the typed query `who invented the telephone` put Antonio Meucci,
Alexander Graham Bell and Oriental Telephone Company first, with 7 of the 10
exact vector top-10 ids in the final top 10.

The data build, measured steps from the logs and the manifest (no download):

| step | time |
|---|---:|
| fetch + extract the pinned dump (311,528 pages read) | 234.9 s |
| embed 150,000 documents (53.0 docs/s) + 200 queries | 2,828.5 s + 3.0 s |
| prepare `.vset` files and exact Top-10 | 57.1 s |
| train the IVF-PQ index (10 k-means + 8 PQ iterations) and pack | 528.1 s + 0.2 s |
| **sum of the steps** | **3,652 s (about 61 min)** |

These are not one timed run: the prepare figure is from a re-run after
`groundtruth.tsv` was added (the first prepare took 85.9 s), and train and pack
are from the build log of the index that is on disk. The original
`prepare + train + pack` shell block took 641.0 s.

`make check` needs no network, no model and no dump: it builds the fixture and
its 32-list index from `scripts/make_small.py`, then runs the whole path. On a
fresh clone from GitHub, with the engine tools already built, it took 29.0 s on
this machine.

## The engine tools called

| tool | call |
|---|---|
| `index_train` | `--vectors data/vectors.vset --out data/train.ivfpq --nlist 512 --m 48 --kpq 256 --iterations 10 --pq-iterations 8 --seed 7 --ram-budget-mb 3072` |
| `index_pack` | `--train data/train.ivfpq --out data/index.ivfpq` |
| `ivfpq_topk` | `--index data/index.ivfpq --vectors data/vectors.vset --queries data/queries.vset --k 100 --nprobe 8` |

`ivfpq_topk` prints the TSV rows `query rank id adc_dist exact_dist` (here
20,000 rows) plus `topk.k`, `topk.nprobe`, `topk.rows`, `topk.queries`,
`topk.min_rows_per_query`, `topk.short_queries`, `topk.scanned_vectors` and
`topk.total_ms`. In the saved run: 200 queries, 20,000 rows,
`min_rows_per_query = 100`, `short_queries = 0`, `scanned_vectors = 536,434`,
`topk.total_ms = 47.370`. The tool's acceptance (`make checktopk` in the
engine) pins its first 64 ids to `ivfpq_search`'s retained checksum.

## Acceptance

`make check` builds a 1,000-document synthetic fixture (36,000 words of
deterministic text, 38,000 with titles, and 384-dimensional vectors; no
network and no model),
trains a 32-list index, runs `ivfpq_topk` on it, and then:

- checks `vector_top100.tsv` against the tool and the engine commit: keys,
  ranks, ascending ADC, ids, exact distances recomputed in numpy;
- recomputes BM25 in Python from the text and requires the top-10 order and
  scores, every candidate's exact distance, and every term table to match;
- requires every vector row in a trace to equal the tool's row;
- recomputes RRF from the trace's two lists and requires the full fused order,
  both terms and every score to match;
- requires the re-ranked order to be the fused list sorted by exact distance,
  each re-ranked row's two RRF terms to match the fused row, `final` to be its
  first 10, and the ground truth and `gt_rank` to match numpy;
- recomputes the four Recall@10 values in `bench.json` from the traces;
- starts the server and compares `/api/trace?id=0&k=10` byte for byte with the
  trace file, serves the trace file from `/traces/q0000.json`, checks that
  `k=3` keeps both orders and cuts `final` to 3, checks `/`, `/healthz`,
  `/api/queries`, `/api/stats` and 40 concurrent requests;
- checks `/api/search` through `scripts/live_stub.py`, an offline stand-in
  for the live helper that replaces only the embedding with a deterministic
  384-dimension word hash and then runs the real `ivfpq_topk` on the fixture:
  the live trace's BM25 list, RRF order, both terms, re-rank, exact top-10,
  engine block and fresh tool rows must match an independent recomputation,
  `k=3` must cut `final` only, a missing or empty `q`, a bad `%` escape and
  `k` out of range must answer 400, invalid UTF-8 must answer 400, and a
  401-byte query (`é` after 399 `a`s) must answer 200 with the text cut to
  399 `a`s;
- requires a query the helper refuses (`stub-refuse`, answered `ok=0`) to get
  a 502 with the helper's message while the same helper stays alive and serves
  the next query; requires malformed `ok=1` replies (`stub-bad-table`: a
  non-numeric ADC field; `stub-bad-count`: a wrong `topk.rows`) to answer 502
  while the helper stays alive and serves the next query; kills the live
  helper and requires the next `/api/search` to
  answer 200 with the same `final` ids, a new helper to exist and `/api/stats`
  to report live search on; starts a server with `--live-timeout-ms 300` and
  requires a query the helper never answers (`stub-hang`) to get a 502 after
  the timeout, the helper to be killed, and the next query to answer 200 with
  the same `final` ids from a new helper; starts a server with a missing live
  script and requires the saved trace to answer 200, `/api/stats` to report
  `live: false` with a reason and `/api/search` to answer 503 with that
  reason; starts a second server with `--no-live` and requires the saved trace
  to answer 200, `/api/stats` to report `live: false` with the reason, and
  `/api/search` to answer 503;
- runs `ivfpq_topk --k 100 --nprobe 8` again on 3 queries and requires 300
  rows, ascending (ADC, id), exact distances against numpy, and the same rows
  as the saved file.

The fixture has 20 queries and 16 topics, so its recall values (0.170 BM25,
0.575 vector, 0.445 fused, 1.000 re-ranked) are a smoke test, not a quality
claim. The real numbers are in `bench/bench.json` and `bench/load.json`.

## Limits

- One host, 150,000 documents, no sharding and no replication.
- Saved queries 0 to 199 use the vector list `make vector` wrote; the server
  searches BM25 live and reads that list. A typed query uses the live path:
  the helper embeds it and runs `ivfpq_topk` fresh (about 1 to 2 s per query),
  one query at a time because there is one helper, and the server scans all
  150,000 embeddings for that query's exact top-10. Live queries are not saved.
- Live search needs `data/model` and `data/index.ivfpq`; without them the server
  starts with `live: false` (the reason is in `live_error`) and the viewer
  disables the search box.
- BM25 is a resident posting-list index; it is not compressed and does not
  evict. The 230 MB embeddings are resident for the exact distances.
- Recall@10 is measured against the exact vector top-10, so BM25, RRF and the
  re-rank are scored on a vector-space notion of relevance, not on human
  judgements.
- The demo is single-process and CPU-only. Out of scope for v1: gRPC, Next.js,
  HNSW, a database and sign-in.

## Layout

```
src/bm25.{h,cpp}        own-code BM25 index, search and term contributions
src/hybrid.{h,cpp}      load the data and the tool's rows, BM25, RRF, exact re-rank, trace JSON
src/tool_table.{h,cpp}  one parser for the ivfpq_topk text table (keys, column line, rows)
src/live_client.{h,cpp} the live-query helper process: protocol, restart, timeout, reply checks
src/hybridd.cpp         HTTP server: viewer, /api/trace, /api/search, /api/queries, /api/stats
src/hybrid_bench.cpp    Recall@10, latency, traces/ and bench/bench.json
src/json.h              small JSON writer
scripts/fetch_corpus.py pinned dump -> docs.tsv, queries.tsv, fetch.json
scripts/embed.py        MiniLM ONNX -> embeddings.npy
scripts/prepare.py      .vset files, exact ground truth, manifest
scripts/vector_topk.py  run ivfpq_topk, validate its output, save vector_top100.tsv
scripts/live_vector.py  embed one typed query, run ivfpq_topk on it, helper for hybridd
scripts/live_stub.py    offline embedding stand-in for live search in make check
scripts/make_small.py   1k-document synthetic fixture for make check
scripts/check.py        independent recomputation and server check
scripts/loadtest.py     threaded load test and peak RSS
web/index.html          one-page viewer with saved-query list and live search box
data/                   text, model, embeddings, index, tool output (built by make data)
traces/, bench/         traces and measured JSON (built by make bench/load)
```
