#!/usr/bin/env python3
"""Download one pinned Simple English Wikipedia dump and extract short documents.

The output is deterministic for a pinned dump and a fixed filter:

  data/docs.tsv       id <TAB> title <TAB> text   (the corpus; id == row)
  data/queries.tsv    id <TAB> title <TAB> text   (held-out query sentences)
  data/fetch.json     source URL, sha256, counts and the filter constants

Every step is a fixed rule: the dump is one URL plus one sha256, pages keep the
dump's own order (ascending page id), and the first N articles that pass the
filters become documents 0..N-1. The next Q articles become queries, so no
query document is in the corpus. Nothing is sampled and nothing is shuffled;
a rerun on the same dump writes the same bytes.

The text is wikitext, cleaned by a deliberately small rule set: comments, refs,
tables, templates, file/category links and HTML tags are removed; internal
links keep their display text; headings keep their words. The result is the
lead of the article, cut to a short document (2 sentences, at most 320 chars).
That keeps documents short enough for a 128-token MiniLM window and leaves the
extraction explainable: every rule below is one regex.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from bz2 import BZ2File

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DUMP_URL = (
    "https://dumps.wikimedia.org/simplewiki/20261201/"
    "simplewiki-20261201-pages-articles.xml.bz2"
)
DUMP_NAME = "simplewiki-20261201-pages-articles.xml.bz2"
DUMP_BYTES = 362_253_974
DUMP_SHA256 = "64be068bb8894bfbfce3bd386d0b90788a5c823a0ad130503f927b83997f7b78"

# One rule per artifact. The template loop is bounded: nested templates collapse
# from the inside out, and 12 passes is far beyond any Simple English lead.
RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
RE_FILE = re.compile(
    r"\[\[(?:File|Image|Category):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I
)
RE_LINK_TEXT = re.compile(r"\[\[([^|\]]*)\|([^\]]*)\]\]")
RE_LINK = re.compile(r"\[\[([^\]]*)\]\]")
RE_EXTERNAL = re.compile(r"\[https?://[^\]]*\]")
RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+$", re.M)
RE_TAG = re.compile(r"<[^>]+>")
RE_BRACES = re.compile(r"\{\{|\}\}")
RE_BOLD = re.compile(r"'{2,}")
RE_SPACE = re.compile(r"\s+")
RE_SENTENCE = re.compile(r"(?<=[.!?])\s+")
RE_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: str, redownload: bool) -> None:
    if not redownload and os.path.exists(path):
        size = os.path.getsize(path)
        if size == DUMP_BYTES and sha256_file(path) == DUMP_SHA256:
            print(f"dump: already complete ({size:,} bytes, sha256 verified)")
            return
        print(f"dump: {size:,} bytes does not match the pin; downloading again")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial = path + ".part"
    if os.path.exists(partial):
        os.remove(partial)
    print(f"dump: {DUMP_URL}")
    started = time.perf_counter()
    resume_from = 0
    if os.path.exists(path):
        resume_from = os.path.getsize(path)
        if resume_from > DUMP_BYTES:
            resume_from = 0
    mode = "ab" if resume_from else "wb"
    request = urllib.request.Request(DUMP_URL)
    if resume_from:
        request.add_header("Range", f"bytes={resume_from}-")
        print(f"dump: resuming at {resume_from:,} bytes")
    with urllib.request.urlopen(request, timeout=120) as response, open(partial, mode) as out:
        total = response.headers.get("Content-Length")
        expected = resume_from + int(total) if total is not None else None
        have = resume_from
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
            have += len(block)
            if expected:
                pct = 100.0 * have / expected
                print(f"\r  {have / 1e6:8.1f} / {expected / 1e6:.1f} MB ({pct:5.1f}%)",
                      end="", flush=True)
    print()
    os.replace(partial, path)
    size = os.path.getsize(path)
    if size != DUMP_BYTES:
        fail(f"{path} is {size:,} bytes, the pin says {DUMP_BYTES:,}")
    digest = sha256_file(path)
    if digest != DUMP_SHA256:
        fail(f"{path} has sha256 {digest}, the pin says {DUMP_SHA256}")
    print(f"dump: {size:,} bytes, sha256 verified, {time.perf_counter() - started:.1f} s")


def clean_wikitext(text: str) -> str:
    text = RE_COMMENT.sub(" ", text)
    text = RE_REF.sub(" ", text)
    text = RE_TABLE.sub(" ", text)
    for _ in range(12):
        reduced = RE_TEMPLATE.sub(" ", text)
        if reduced == text:
            break
        text = reduced
    text = RE_FILE.sub(" ", text)
    text = RE_LINK_TEXT.sub(r"\2", text)
    text = RE_LINK.sub(r"\1", text)
    text = RE_EXTERNAL.sub(" ", text)
    text = RE_HEADING.sub(r"\1. ", text)
    text = RE_TAG.sub(" ", text)
    text = RE_BRACES.sub(" ", text)
    text = RE_BOLD.sub("", text)
    text = html.unescape(text)
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    text = RE_SPACE.sub(" ", text)
    # Empty punctuation left behind by a removed template reads as a gap.
    for pair in ("()", "[]", " ,", " .", " ;", " :"):
        while pair in text:
            text = text.replace(pair, " ")
    return text.strip(" .,;:")


def sentences(text: str, count: int, max_chars: int) -> str:
    parts = [part.strip() for part in RE_SENTENCE.split(text) if part.strip()]
    if not parts:
        return ""
    chosen = " ".join(parts[:count])
    if len(chosen) > max_chars:
        cut = chosen[:max_chars]
        space = cut.rfind(" ")
        chosen = cut[:space] if space > max_chars // 2 else cut
        chosen = chosen.rstrip(" ,;:-")
        if not chosen.endswith((".", "!", "?")):
            chosen += "."
    return chosen


def words(text: str) -> int:
    return len(RE_WORD.findall(text))


def is_usable(title: str, text: str, min_words: int) -> bool:
    if len(title) < 2 or len(text) < 80:
        return False
    lowered = title.lower()
    if "disambiguation" in lowered or lowered.startswith(("list of", "lists of")):
        return False
    if "may refer to" in text.lower():
        return False
    if words(text) < min_words:
        return False
    return True


def extract(dump_path: str, docs_wanted: int, queries_wanted: int, min_words: int,
            max_chars: int):
    docs = []
    queries = []
    pages = 0
    skipped = {"not_main": 0, "redirect": 0, "short": 0}
    started = time.perf_counter()
    with BZ2File(dump_path, "r") as stream:
        context = ET.iterparse(stream, events=("end",))
        for _event, element in context:
            if not element.tag.endswith("page"):
                continue
            pages += 1
            title_el = element.find("{*}title")
            ns_el = element.find("{*}ns")
            redirect = element.find("{*}redirect")
            revision = element.find("{*}revision")
            text_el = None
            if revision is not None:
                text_el = revision.find("{*}text")
            title = (title_el.text or "").strip() if title_el is not None else ""
            namespace = (ns_el.text or "").strip() if ns_el is not None else ""
            raw = (text_el.text or "") if text_el is not None else ""
            element.clear()
            if context.root is not None:
                context.root.clear()
            if namespace != "0" or not title or redirect is not None:
                skipped["not_main" if namespace != "0" else "redirect"] += 1
                continue
            if raw.lstrip().upper().startswith("#REDIRECT"):
                skipped["redirect"] += 1
                continue
            text = clean_wikitext(raw)
            lead = sentences(text, 2, max_chars)
            if not is_usable(title, lead, min_words):
                skipped["short"] += 1
                continue
            if len(docs) < docs_wanted:
                docs.append((title, lead))
                continue
            if len(queries) < queries_wanted:
                query = sentences(lead, 2, 220)
                if words(query) < 5:
                    skipped["short"] += 1
                    continue
                queries.append((title, query))
            if len(docs) == docs_wanted and len(queries) == queries_wanted:
                break
            if pages % 20000 == 0:
                print(f"  pages={pages:,} docs={len(docs):,} queries={len(queries)}")
    elapsed = time.perf_counter() - started
    return docs, queries, pages, skipped, elapsed


def write_tsv(path: str, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for index, (title, text) in enumerate(rows):
            flat_title = RE_SPACE.sub(" ", title).replace("\t", " ")
            flat_text = RE_SPACE.sub(" ", text).replace("\t", " ")
            handle.write(f"{index}\t{flat_title}\t{flat_text}\n")


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the pinned Simple English Wikipedia dump and extract documents."
    )
    parser.add_argument("--out", default=os.path.join(ROOT, "data"), help="output directory")
    parser.add_argument("--docs", type=int, default=150_000, help="documents (default 150000)")
    parser.add_argument("--queries", type=int, default=200,
                        help="held-out queries (default 200)")
    parser.add_argument("--min-words", type=int, default=12,
                        help="minimum words in a document (default 12)")
    parser.add_argument("--max-chars", type=int, default=320,
                        help="maximum document characters (default 320)")
    parser.add_argument("--force", action="store_true", help="re-extract over existing files")
    parser.add_argument("--redownload", action="store_true", help="ignore the local dump")
    args = parser.parse_args(argv)

    if not 100_000 <= args.docs <= 200_000:
        parser.error("--docs must be in 100000..200000")
    if args.queries < 1 or args.min_words < 3 or args.max_chars < 100:
        parser.error("--queries, --min-words and --max-chars are out of range")

    os.makedirs(args.out, exist_ok=True)
    docs_path = os.path.join(args.out, "docs.tsv")
    queries_path = os.path.join(args.out, "queries.tsv")
    if not args.force and all(os.path.exists(p) for p in (docs_path, queries_path)):
        print(f"corpus: {docs_path} and {queries_path} exist; pass --force to rebuild")
        return 0

    dump_path = os.path.join(args.out, "raw", DUMP_NAME)
    download(dump_path, args.redownload)

    print(f"extract: {args.docs:,} documents + {args.queries} held-out queries ...")
    docs, queries, pages, skipped, elapsed = extract(
        dump_path, args.docs, args.queries, args.min_words, args.max_chars
    )
    if len(docs) != args.docs:
        fail(f"the dump produced {len(docs):,} documents, {args.docs:,} were asked for")
    if len(queries) != args.queries:
        fail(f"the dump produced {len(queries)} queries, {args.queries} were asked for")

    write_tsv(docs_path, docs)
    write_tsv(queries_path, queries)
    total_words = sum(words(text) for _title, text in docs) + sum(
        words(title) for title, _text in docs
    )
    stats = {
        "source": {
            "url": DUMP_URL,
            "file": DUMP_NAME,
            "bytes": DUMP_BYTES,
            "sha256": DUMP_SHA256,
            "snapshot": "20261201",
        },
        "documents": {
            "count": len(docs),
            "total_words": total_words,
            "mean_words": round(total_words / len(docs), 2),
            "max_chars": args.max_chars,
            "min_words": args.min_words,
            "selection": "first eligible pages in dump order; the lead 2 sentences",
        },
        "queries": {
            "count": len(queries),
            "source": "the next eligible pages after the corpus, first 2 sentences",
        },
        "pages_read": pages,
        "skipped": skipped,
        "extract_seconds": round(elapsed, 2),
    }
    with open(os.path.join(args.out, "fetch.json"), "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
        handle.write("\n")
    print(
        f"corpus: {len(docs):,} docs, {total_words:,} words "
        f"({total_words / len(docs):.1f}/doc), {len(queries)} queries, "
        f"{pages:,} pages read, {elapsed:.1f} s"
    )
    for name, count in skipped.items():
        print(f"  skipped {name}: {count:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
