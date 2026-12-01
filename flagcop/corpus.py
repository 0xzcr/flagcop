"""
The knowledge base: every option entry of the man pages installed here, plus one summary
chunk (NAME and SYNOPSIS) per command. Retrieval fuses BM25 and embeddings like git-why.
"""

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from flagcop.bm25 import BM25
from flagcop.manpages import man_page

# everyday text, file and date tools; only the ones installed with a man page are indexed
COMMANDS = """awk base64 basename cat comm cp cut date df diff dirname ditto du file find fold grep gzip
head join ln ls md5 mkdir mktemp mv nl od paste readlink realpath rev rsync sed seq shasum sort split
stat strings tail tar tee touch tr uniq wc xargs zip unzip""".split()
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE = Path(".flagcop")
RRF_K = 60


@dataclass
class Chunk:
    command: str
    kind: str      # "summary", "option" or "passage"
    text: str


def command_chunks(command: str) -> list[Chunk]:
    page = man_page(command)
    if page is None:
        return []
    chunks = [Chunk(command, "summary", f"{command}: {page.summary}\nSYNOPSIS: {page.synopsis}")]
    seen = set()
    for option in page.options.values():
        if option.text in seen or option.text.endswith("(listed in the synopsis)"):
            continue        # aliases share one entry; synopsis-only flags have no description
        seen.add(option.text)
        chunks.append(Chunk(command, "option", f"{command} ({page.summary}) {option.text[:700]}"))
    chunks.extend(passage_chunks(command, page.passages))
    return chunks


def passage_chunks(command: str, passages: list[tuple[str, str]]) -> list[Chunk]:
    """Consecutive paragraphs of one section, merged up to ~600 characters (stat's FORMATS is many one-liners)."""
    chunks, section, buffer = [], "", ""
    for passage_section, text in passages:
        if buffer and (passage_section != section or len(buffer) > 600):
            chunks.append(Chunk(command, "passage", f"{command} {section}: {buffer}"))
            buffer = ""
        section = passage_section
        buffer = f"{buffer} {text}".strip()
    if buffer:
        chunks.append(Chunk(command, "passage", f"{command} {section}: {buffer}"))
    return chunks


@cache
def embedder():
    from sentence_transformers import SentenceTransformer  # imported late: it pulls in torch

    return SentenceTransformer(EMBEDDING_MODEL)


def ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    positions = np.empty(len(order), dtype=int)
    positions[order] = np.arange(len(order))
    return positions


class Corpus:
    def __init__(self, commands: list[str] = COMMANDS):
        self.chunks = []
        for command in commands:
            self.chunks.extend(command_chunks(command))
        self.commands = sorted({chunk.command for chunk in self.chunks})
        self.bm25 = BM25([chunk.text for chunk in self.chunks])
        self.vectors = self.load_vectors()

    def load_vectors(self) -> np.ndarray:
        """Embeddings are cached by the corpus text, so a changed man page re-embeds."""
        digest = hashlib.sha256(json.dumps([chunk.text for chunk in self.chunks]).encode()).hexdigest()[:16]
        path = CACHE / f"vectors-{digest}.npy"
        if path.exists():
            return np.load(path)
        vectors = embedder().encode([chunk.text for chunk in self.chunks], batch_size=64, normalize_embeddings=True)
        CACHE.mkdir(exist_ok=True)
        np.save(path, vectors)
        return vectors

    def retrieve(self, query: str, k: int = 8, commands: set[str] | None = None) -> list[Chunk]:
        """Top-k chunks by reciprocal rank fusion of BM25 and embeddings, optionally for some commands only."""
        keyword = np.asarray(self.bm25.scores(query))
        semantic = self.vectors @ embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        fused = 1 / (RRF_K + ranks(keyword)) + 1 / (RRF_K + ranks(semantic))
        picked = []
        for position in np.argsort(-fused, kind="stable"):
            chunk = self.chunks[position]
            if commands is None or chunk.command in commands:
                picked.append(chunk)
            if len(picked) == k:
                break
        return picked

    def summary(self, command: str) -> Chunk | None:
        return next((chunk for chunk in self.chunks if chunk.command == command and chunk.kind == "summary"), None)


@cache
def corpus() -> Corpus:
    return Corpus()
