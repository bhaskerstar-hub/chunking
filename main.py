#!/usr/bin/env python3
"""
RAG Chunking Strategy Benchmark
Compares Fixed, Recursive, and Semantic chunking against BM25 (vectorless RAG)
Source: "Building Applications with AI Agents" — Michael Albada (O'Reilly, 2025)

Usage:
    export OPENAI_API_KEY="sk-..."
    python main.py

Dependencies:
    pip install openai pypdf rank-bm25 nltk scikit-learn numpy

Estimated cost: ~$0.08 for the full benchmark run
Estimated time: ~12-15 minutes
"""

import os
import re
import json
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Tuple

import nltk
from pypdf import PdfReader
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

# Ensure NLTK sentence tokenizer is available
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.tokenize import sent_tokenize


# ─── Configuration ────────────────────────────────────────────────────────────

PDF_PATH     = "BuildingAgents.pdf"
EMBED_MODEL  = "text-embedding-3-small"
CHAT_MODEL   = "gpt-4o-mini"
TOP_K        = 5          # chunks retrieved per query
CHUNK_SIZE   = 512        # chars for fixed / recursive strategies
CHUNK_OVERLAP = 64

# 10 questions that span factual recall, multi-hop reasoning, and
# conceptual understanding — designed to stress different retrieval approaches.
QUESTIONS = [
    "What are the seven types of agents described in the book? Give a brief description of each.",
    "How does BM25 scoring determine the relevance of a document to a search query? Explain term frequency, inverse document frequency, and document-length normalization.",
    "What is the difference between the actor role and the critic role in actor-critic multiagent coordination?",
    "What is semantic chunking and how does it decide where to place chunk boundaries differently from fixed-size or recursive approaches?",
    "The book describes four human roles as agent autonomy increases: executor, reviewer, collaborator, and governor. What are the responsibilities and interface needs of each?",
    "What does the acronym MAESTRO stand for, and what are the seven security layers it defines for agentic AI systems?",
    "How does the Reflexion technique improve agent performance without modifying any model weights or parameters?",
    "What are the three main categories of tools in LangChain (local tools, API-based tools, and MCP tools) and what distinguishes each category?",
    "Why does GraphRAG outperform standard RAG for complex multi-hop questions, and what are its three core components?",
    "What monitoring patterns does the book recommend for safely deploying changes to production agents, such as shadow mode and canary deployments?",
]


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    chunk_id: int


@dataclass
class RetrievalResult:
    query: str
    chunks: List[Chunk]
    scores: List[float] = field(default_factory=list)


@dataclass
class QAResult:
    question: str
    strategy: str
    answer: str
    context_preview: str   # first 300 chars of the assembled context
    faithfulness: float    # 0–10, from LLM judge
    relevance: float       # 0–10, from LLM judge
    latency_ms: float
    num_chunks_indexed: int


# ─── Document Loading ─────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text


# ─── Chunking: Fixed ──────────────────────────────────────────────────────────

def fixed_chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """Naive sliding window over characters."""
    chunks, cid, start = [], 0, 0
    while start < len(text):
        body = text[start : start + size].strip()
        if body:
            chunks.append(Chunk(text=body, chunk_id=cid))
            cid += 1
        start += size - overlap
    return chunks


# ─── Chunking: Recursive ─────────────────────────────────────────────────────

def recursive_chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """
    Try to split on progressively finer boundaries:
    paragraph breaks → newlines → sentence ends → spaces.
    Never cuts mid-sentence when a natural boundary exists within size.
    """
    def _split(t: str, separators: List[str]) -> List[str]:
        if not separators or len(t) <= size:
            return [t]
        sep, rest_seps = separators[0], separators[1:]
        parts = t.split(sep)
        result, current = [], ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) <= size:
                current = candidate
            else:
                if current:
                    result.append(current)
                if len(part) > size:
                    result.extend(_split(part, rest_seps))
                    current = ""
                else:
                    current = part
        if current:
            result.append(current)
        return result

    raw = _split(text, ["\n\n", "\n", ". ", " "])
    chunks, cid = [], 0
    for raw_text in raw:
        body = raw_text.strip()
        if not body:
            continue
        if cid > 0 and overlap > 0:
            body = chunks[-1].text[-overlap:] + " " + body
        chunks.append(Chunk(text=body, chunk_id=cid))
        cid += 1
    return chunks


# ─── Chunking: Semantic ───────────────────────────────────────────────────────

def _embed_batch(client: OpenAI, texts: List[str], batch: int = 100) -> np.ndarray:
    """Embed a list of strings in batches; returns (N, D) float32 array."""
    all_embs: List[List[float]] = []
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i : i + batch])
        all_embs.extend([e.embedding for e in resp.data])
    return np.array(all_embs, dtype=np.float32)


def semantic_chunk(
    text: str,
    client: OpenAI,
    window_size: int = 5,
    breakpoint_percentile: int = 90,
    min_chars: int = 200,
    max_chars: int = 2000,
) -> List[Chunk]:
    """
    Split the document where the writing topic genuinely changes.

    Algorithm:
      1. Tokenise into sentences.
      2. Build overlapping windows of `window_size` sentences to smooth noise.
      3. Embed every window.
      4. Mark a breakpoint wherever cosine distance between adjacent windows
         exceeds the `breakpoint_percentile` threshold.
      5. Assemble sentences between breakpoints into chunks; enforce size bounds.
    """
    sentences = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 20]
    if len(sentences) < window_size * 2:
        return fixed_chunk(text)

    half = window_size // 2
    windows = [
        " ".join(sentences[max(0, i - half) : min(len(sentences), i + half + 1)])
        for i in range(len(sentences))
    ]

    print(f"    Embedding {len(windows):,} sentence windows (may take a minute)...")
    embs = _embed_batch(client, windows)

    distances = [
        1.0 - float(cosine_similarity(embs[i : i + 1], embs[i + 1 : i + 2])[0, 0])
        for i in range(len(embs) - 1)
    ]

    threshold = np.percentile(distances, breakpoint_percentile)
    breakpoints = {i + 1 for i, d in enumerate(distances) if d > threshold}

    # Group sentences into chunks
    raw_chunks: List[str] = []
    current: List[str] = []
    for i, sent in enumerate(sentences):
        if i in breakpoints and current:
            body = " ".join(current).strip()
            if len(body) >= min_chars:
                raw_chunks.append(body)
                current = []
        current.append(sent)
    if current:
        raw_chunks.append(" ".join(current).strip())

    # Enforce max_chars by splitting at sentence boundaries
    final_texts: List[str] = []
    for body in raw_chunks:
        if len(body) <= max_chars:
            final_texts.append(body)
        else:
            sents = sent_tokenize(body)
            mid = len(sents) // 2
            final_texts.append(" ".join(sents[:mid]).strip())
            final_texts.append(" ".join(sents[mid:]).strip())

    return [Chunk(text=t, chunk_id=i) for i, t in enumerate(final_texts) if t]


# ─── Retrieval: Vector Store ──────────────────────────────────────────────────

class VectorStore:
    def __init__(self, client: OpenAI, chunks: List[Chunk]):
        self.client = client
        self.chunks = chunks
        texts = [c.text for c in chunks]
        print(f"    Embedding {len(texts):,} chunks...")
        self._index = _embed_batch(client, texts)

    def retrieve(self, query: str, k: int = TOP_K) -> RetrievalResult:
        q_emb = _embed_batch(self.client, [query])
        sims = cosine_similarity(q_emb, self._index)[0]
        top = np.argsort(sims)[::-1][:k]
        return RetrievalResult(
            query=query,
            chunks=[self.chunks[i] for i in top],
            scores=[float(sims[i]) for i in top],
        )


# ─── Retrieval: BM25 (Vectorless) ─────────────────────────────────────────────

class BM25Store:
    """
    Pure keyword retrieval — no embeddings, no API calls during index or retrieval.
    Fast and surprisingly competitive for exact-terminology questions.
    """

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        tokenized = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return [w for w in text.split() if len(w) > 2]

    def retrieve(self, query: str, k: int = TOP_K) -> RetrievalResult:
        scores = self.bm25.get_scores(self._tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return RetrievalResult(
            query=query,
            chunks=[self.chunks[i] for i in top],
            scores=[float(scores[i]) for i in top],
        )


# ─── Generation ───────────────────────────────────────────────────────────────

def answer_question(client: OpenAI, question: str, context: str) -> str:
    prompt = (
        "Use only the passages below to answer the question. "
        "If the answer cannot be found in the passages, say so explicitly.\n\n"
        f"PASSAGES:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


# ─── Evaluation (LLM-as-Judge) ────────────────────────────────────────────────

def judge_answer(
    client: OpenAI, question: str, answer: str, context: str
) -> Tuple[float, float]:
    """Score the answer on Faithfulness and Relevance (0–10 each)."""
    prompt = f"""You are an impartial evaluator of RAG system answers.

QUESTION: {question}

CONTEXT (what the system retrieved):
{context[:1400]}

GENERATED ANSWER:
{answer}

Score strictly on a 0–10 integer scale:
- FAITHFULNESS: Is every claim in the answer grounded in the context?
  (10 = fully supported, 0 = hallucinated with no basis in context)
- RELEVANCE: Does the answer actually address what was asked?
  (10 = complete and direct, 0 = off-topic or empty)

Reply with JSON only: {{"faithfulness": <int>, "relevance": <int>}}"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    scores = json.loads(resp.choices[0].message.content)
    return float(scores.get("faithfulness", 0)), float(scores.get("relevance", 0))


# ─── Pipeline Runner ──────────────────────────────────────────────────────────

def run_strategy(
    name: str,
    retriever,
    num_chunks: int,
    client: OpenAI,
) -> List[QAResult]:
    results: List[QAResult] = []
    for i, question in enumerate(QUESTIONS):
        print(f"    Q{i+1:02d}: {question[:65]}...")
        t0 = time.time()

        ret = retriever.retrieve(question)
        context = "\n\n---\n\n".join(c.text for c in ret.chunks)
        answer = answer_question(client, question, context)
        latency_ms = (time.time() - t0) * 1000

        faithfulness, relevance = judge_answer(client, question, answer, context)

        results.append(
            QAResult(
                question=question,
                strategy=name,
                answer=answer,
                context_preview=context[:300],
                faithfulness=faithfulness,
                relevance=relevance,
                latency_ms=latency_ms,
                num_chunks_indexed=num_chunks,
            )
        )
        time.sleep(0.4)   # stay well under RPM limits

    return results


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(all_results: Dict[str, List[QAResult]]) -> Dict[str, Dict]:
    W = 90
    print("\n" + "═" * W)
    print("  RAG CHUNKING BENCHMARK  ·  Building Applications with AI Agents")
    print("═" * W)

    summary: Dict[str, Dict] = {}
    for name, results in all_results.items():
        faith = np.mean([r.faithfulness for r in results])
        rel   = np.mean([r.relevance   for r in results])
        lat   = np.mean([r.latency_ms  for r in results])
        n_ch  = results[0].num_chunks_indexed
        avg   = (faith + rel) / 2.0
        summary[name] = dict(faithfulness=faith, relevance=rel, avg=avg,
                             latency=lat, chunks=n_ch)

    # Summary table
    print(f"\n  {'Strategy':<26} {'Chunks':>8} {'Faith.':>8} {'Relev.':>8} {'Avg':>8} {'ms/Q':>8}")
    print(f"  {'─'*26} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    for name, s in summary.items():
        marker = "  ◀ BEST" if s["avg"] == max(v["avg"] for v in summary.values()) else ""
        print(f"  {name:<26} {s['chunks']:>8,} {s['faithfulness']:>8.1f} "
              f"{s['relevance']:>8.1f} {s['avg']:>8.1f} {s['latency']:>8.0f}{marker}")

    # Per-question breakdown
    print(f"\n  Per-question scores  (Faithfulness / Relevance)")
    strat_names = list(all_results.keys())
    header = f"  {'Q':<5}" + "".join(f"{n[:19]:<21}" for n in strat_names)
    print(header)
    print(f"  {'─'*5}" + "─" * (21 * len(strat_names)))
    for qi in range(len(QUESTIONS)):
        row = f"  Q{qi+1:<4}"
        for name in strat_names:
            r = all_results[name][qi]
            row += f"{r.faithfulness:.0f} / {r.relevance:.0f}            "[:21]
        print(row)

    best = max(summary, key=lambda n: summary[n]["avg"])
    print(f"\n  WINNER: {best}  (avg {summary[best]['avg']:.1f} / 10.0)")
    print("═" * W + "\n")
    return summary


def save_results(all_results: Dict[str, List[QAResult]], path: str = "benchmark_results.json"):
    out = {
        name: [
            {
                "question": r.question,
                "answer": r.answer,
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "latency_ms": round(r.latency_ms, 1),
            }
            for r in results
        ]
        for name, results in all_results.items()
    }
    Path(path).write_text(json.dumps(out, indent=2))
    print(f"  Full Q&A and scores saved → {path}")


# ─── Image Generation (DALL-E 3) ─────────────────────────────────────────────

def generate_comparison_image(client: OpenAI, output_path: str = "chunking_vs_vectorless.png"):
    """
    Generate a DALL-E 3 visualization contrasting semantic chunking (neural) vs
    BM25 vectorless RAG (statistical). Run this separately after the benchmark.
    """
    import urllib.request

    prompt = """
    A stunning, cinematic split-screen technical art poster on a deep navy background.

    LEFT HALF — labelled "Semantic Chunking RAG":
    A glowing brain-like neural network floats in violet-blue light. Fragments of text
    orbit it like planets — each fragment a different color representing a different
    topic cluster (blue for memory, green for tools, gold for security). Luminous
    embedding vectors connect related fragments as threads of light. A magnifying glass
    focuses a search beam on the most semantically relevant cluster, highlighting it
    with brilliant white light.

    RIGHT HALF — labelled "BM25 Vectorless RAG":
    A classic inverted index visualized as a glowing amber card-catalog tower.
    Keywords float upward as bright orange sparks. Bar charts of term frequencies
    pulse with warm yellow light. No neural connections — only direct keyword-to-document
    arrows in gold. Clean, mathematical, powerful.

    CENTER DIVIDER: A sharp vertical line of electric white light with the word
    "VS" in bold white text.

    BOTTOM: The subtitle "RAG Strategies: Neural Understanding vs Keyword Precision"
    in clean white sans-serif.

    Style: Dark sci-fi editorial, cinematic lighting, ultra-detailed, 8K resolution,
    dramatic contrast between the cool blue-violet left and warm amber-gold right.
    """

    print("  Generating cover image with DALL-E 3 (HD, 1792×1024)...")
    resp = client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        size="1792x1024",
        quality="hd",
        n=1,
    )
    url = resp.data[0].url
    urllib.request.urlretrieve(url, output_path)
    print(f"  Image saved → {output_path}")
    print(f"  Direct URL  → {url}")
    return url


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. "
            "Run: export OPENAI_API_KEY='sk-...'"
        )
    client = OpenAI(api_key=api_key)

    print(f"\nLoading {PDF_PATH}...")
    text = load_pdf(PDF_PATH)
    char_count = len(text)
    print(f"  {char_count:,} characters extracted from PDF")

    # ── Build chunk sets ──────────────────────────────────────────────────────
    print("\n── Building chunks ───────────────────────────────────────────────────")

    print("  [1/4] Fixed chunking (512 chars, 64 overlap)...")
    fc = fixed_chunk(text)
    print(f"        {len(fc):,} chunks  |  avg {np.mean([len(c.text) for c in fc]):.0f} chars each")

    print("  [2/4] Recursive chunking (512 chars, 64 overlap)...")
    rc = recursive_chunk(text)
    print(f"        {len(rc):,} chunks  |  avg {np.mean([len(c.text) for c in rc]):.0f} chars each")

    print("  [3/4] Semantic chunking (90th-percentile breakpoints)...")
    sc = semantic_chunk(text, client, breakpoint_percentile=90)
    print(f"        {len(sc):,} chunks  |  avg {np.mean([len(c.text) for c in sc]):.0f} chars each")

    print("  [4/4] BM25 shares the fixed split — no embeddings needed")
    bc = fixed_chunk(text)   # same boundaries, different retrieval

    # ── Build retrieval indexes ───────────────────────────────────────────────
    print("\n── Building indexes ──────────────────────────────────────────────────")

    print("  Fixed vector index...")
    fv = VectorStore(client, fc)

    print("  Recursive vector index...")
    rv = VectorStore(client, rc)

    print("  Semantic vector index...")
    sv = VectorStore(client, sc)

    print("  BM25 index (no API calls)...")
    bv = BM25Store(bc)

    # ── Run benchmark ─────────────────────────────────────────────────────────
    all_results: Dict[str, List[QAResult]] = {}

    strategies = [
        ("Fixed Chunking",     fv, len(fc)),
        ("Recursive Chunking", rv, len(rc)),
        ("Semantic Chunking",  sv, len(sc)),
        ("BM25 (Vectorless)",  bv, len(bc)),
    ]

    for name, retriever, n_chunks in strategies:
        print(f"\n── {name}  ({n_chunks:,} chunks indexed) ────────────────────────")
        all_results[name] = run_strategy(name, retriever, n_chunks, client)

    # ── Report ────────────────────────────────────────────────────────────────
    summary = print_report(all_results)
    save_results(all_results)

    # Show one sample answer per strategy for Q1
    print("── Sample Answers — Q1 ───────────────────────────────────────────────")
    print(f"Q: {QUESTIONS[0]}\n")
    for name, results in all_results.items():
        ans = results[0].answer
        print(f"[{name}]  F={results[0].faithfulness:.0f}  R={results[0].relevance:.0f}")
        print(ans[:350] + ("…" if len(ans) > 350 else ""))
        print()

    # ── Optional: generate cover image ────────────────────────────────────────
    print("── Generating comparison image ───────────────────────────────────────")
    try:
        generate_comparison_image(client)
    except Exception as e:
        print(f"  Image generation skipped: {e}")


if __name__ == "__main__":
    main()
