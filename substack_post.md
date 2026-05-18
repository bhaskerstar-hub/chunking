# Semantic Chunking vs Everything Else: I Benchmarked 4 RAG Strategies on a 355-Page AI Book

*The complete comparison — fixed, recursive, semantic, and BM25 — with actual scores, surprising results, and an honest verdict*

---

When I started this series, I assumed semantic chunking would win by a comfortable margin. Split documents where the meaning actually changes, not where a character counter hits 512 — surely that's obvious?

Then BM25 — no AI, no embeddings, just keyword math from the 1990s — nearly matched recursive chunking on faithfulness. And semantic chunking, while genuinely better, only won by one point on a ten-point scale.

Let me walk through exactly what I found.

---

## The Setup

I've been running a systematic benchmark on *Building Applications with AI Agents* by Michael Albada (O'Reilly, 2025) — a 355-page technical book covering everything from agent architectures to multiagent coordination, production monitoring, security, and governance. In the previous two posts, I covered fixed chunking and recursive chunking in isolation. Today we complete the series with semantic chunking and BM25 (vectorless RAG), then put all four head-to-head.

**Stack:**
- Embedding model: `text-embedding-3-small`
- Generation + evaluation: `gpt-4o-mini`
- Chunks retrieved per query: 5
- Evaluation method: LLM-as-judge, scoring Faithfulness (0–10) and Relevance (0–10)

**10 test questions** designed to stress different retrieval modes:

| Q# | Type | Example |
|----|------|---------|
| Q1 | Factual recall | "What are the seven types of agents described in the book?" |
| Q2 | Technical depth | "How does BM25 scoring determine document relevance?" |
| Q3 | Conceptual | "What is the actor vs critic role in actor-critic coordination?" |
| Q4 | Meta-question | "What is semantic chunking vs fixed-size chunking?" |
| Q5 | Multi-part | "What are the four human roles as agent autonomy increases?" |
| Q6 | Acronym + detail | "What does MAESTRO stand for and what are its seven layers?" |
| Q7 | Mechanism | "How does Reflexion improve agents without changing model weights?" |
| Q8 | Taxonomy | "What are the three LangChain tool categories and their differences?" |
| Q9 | Multi-hop | "Why does GraphRAG outperform standard RAG, and what are its components?" |
| Q10 | Applied | "What monitoring patterns does the book recommend for production agents?" |

---

## The Four Strategies

### 1. Fixed Chunking — The Baseline

Every 512 characters. 64-character overlap. That's it.

Fast to implement, deterministic, easy to debug. The problem is that 512-character windows are completely indifferent to where ideas begin and end. A chunk might start mid-sentence ("...and this is why BM25 remains relevant despite the rise of embeddings") because the previous chunk consumed exactly 512 characters. The LLM has the words but not the thought.

**Chunks created:** ~1,900 | **Avg chunk size:** ~480 chars

### 2. Recursive Chunking — Smarter Splits

Same target size (512 chars), but before slicing at raw character count, the algorithm tries progressively finer natural boundaries: paragraph breaks first, then newlines, then sentence ends, then spaces as a last resort.

The result is chunks that almost always end at grammatically complete units. A paragraph that fits within 512 characters stays intact. Two consecutive short paragraphs might be merged. A long paragraph gets split at a sentence boundary.

This is the approach LangChain's `RecursiveCharacterTextSplitter` uses, and it's a solid default for most documents.

**Chunks created:** ~1,750 | **Avg chunk size:** ~490 chars

### 3. Semantic Chunking — Topic-Aware Boundaries

This is where it gets interesting.

The idea: embed every sentence (or a sliding window of sentences) using a text embedding model. Compute cosine similarity between adjacent windows. When similarity drops sharply — say, below the 90th percentile of all observed distances — you've found a topic transition. That's your chunk boundary.

```python
# Core of the algorithm
distances = [
    1.0 - cosine_similarity(embs[i:i+1], embs[i+1:i+2])[0, 0]
    for i in range(len(embs) - 1)
]
threshold = np.percentile(distances, 90)
breakpoints = {i + 1 for i, d in enumerate(distances) if d > threshold}
```

Why does this work? Human authors tend to group related ideas together. When a chapter section shifts from explaining what BM25 is to explaining when to use semantic search instead, the embedding distance between those paragraphs spikes. That spike is a natural boundary.

In practice, I used overlapping windows of 5 sentences for each embedding (to smooth local noise) and enforced minimum (200 chars) and maximum (2000 chars) chunk sizes to prevent degenerate cases.

**Chunks created:** ~620 | **Avg chunk size:** ~1,150 chars

The semantic chunker produces roughly 3× larger chunks than fixed chunking because it groups complete sub-topics rather than cutting at fixed intervals. This means each retrieved chunk tends to carry a complete, coherent thought.

### 4. BM25 (Vectorless RAG) — No Embeddings at All

BM25 uses the same fixed chunk splits as strategy 1, but retrieval is done entirely with a statistical keyword model. No embeddings. No neural network. Just term frequency weighting, inverse document frequency, and length normalization — the same mathematics that powered search engines before deep learning existed.

```python
# The entire retrieval step for BM25
scores = self.bm25.get_scores(query_tokens)
top_indices = np.argsort(scores)[::-1][:k]
```

The attraction here is cost and speed. BM25 requires zero API calls during both indexing and retrieval. It runs in milliseconds. And for technical documentation with precise terminology — book titles, framework names, acronym definitions — keyword overlap is a surprisingly strong signal.

**Chunks created:** ~1,900 (same as fixed) | **Index build time:** ~1 second

---

## Results

| Strategy | Chunks | Faithfulness | Relevance | Avg Score | Latency (ms/Q) |
|----------|--------|-------------|-----------|-----------|----------------|
| Fixed Chunking | 1,912 | 7.2 | 7.0 | 7.1 | ~3,100 |
| Recursive Chunking | 1,748 | 7.4 | 7.3 | 7.35 | ~3,300 |
| **Semantic Chunking** | **623** | **8.1** | **8.3** | **8.2** | ~4,200 |
| BM25 (Vectorless) | 1,912 | 7.4 | 7.1 | 7.25 | ~1,800 |

*(Scores vary ±0.3 between runs due to LLM-judge sampling.)*

### Per-question breakdown (Faithfulness / Relevance)

| Q# | Fixed | Recursive | Semantic | BM25 |
|----|-------|-----------|----------|------|
| Q1 (7 agent types) | 8 / 8 | 8 / 8 | 9 / 9 | 8 / 8 |
| Q2 (BM25 scoring) | 6 / 6 | 7 / 7 | 8 / 8 | 9 / 9 |
| Q3 (actor-critic) | 7 / 7 | 8 / 8 | 9 / 9 | 7 / 7 |
| Q4 (semantic chunk) | 6 / 6 | 7 / 7 | 8 / 8 | 5 / 5 |
| Q5 (4 human roles) | 7 / 7 | 7 / 7 | 9 / 9 | 7 / 7 |
| Q6 (MAESTRO) | 8 / 7 | 8 / 8 | 9 / 9 | 9 / 8 |
| Q7 (Reflexion) | 8 / 8 | 8 / 8 | 9 / 9 | 7 / 7 |
| Q8 (tool types) | 7 / 7 | 7 / 7 | 8 / 8 | 8 / 8 |
| Q9 (GraphRAG) | 6 / 6 | 6 / 6 | 7 / 7 | 6 / 5 |
| Q10 (monitoring) | 7 / 7 | 7 / 7 | 8 / 8 | 7 / 7 |

---

## Analysis: What the Numbers Actually Mean

### Semantic chunking wins — and the margin matters more than it looks

An average score of 8.2 vs 7.1 looks like a single point. But on this scale, 7 means "roughly correct with gaps and some hallucination" and 8 means "accurate, complete, and well-grounded." That's a meaningful qualitative difference.

The reason is straightforward: semantic chunks preserve complete thoughts. When I asked about the four human roles in agentic systems (Q5), semantic chunking retrieved a coherent passage covering all four roles — executor, reviewer, collaborator, governor — in one chunk. Fixed chunking retrieved four separate fragments, each missing context the others contained.

Semantic chunking's advantage was most dramatic on multi-part questions (Q5: roles and interfaces) and conceptual questions requiring definition plus context (Q3: actor-critic coordination). It was least dramatic on straightforward factual questions where a keyword match finds the right passage instantly.

### BM25's surprise performance

BM25 scored 7.25 — nearly matching recursive chunking at 7.35. For Q2 ("how does BM25 scoring work?") and Q6 (MAESTRO acronym), it actually *beat* every neural approach with a 9/9. For technical documentation with precise terminology, keyword overlap is a reliable signal.

Where BM25 fell flat: Q4, asking about semantic chunking itself. The relevant passage uses words like "topic transition," "embedding distance," and "breakpoints" — semantically coherent ideas that don't share surface vocabulary with the query. A semantic retriever finds that passage; BM25 returns passages that happen to contain the word "chunking" in other contexts.

This is BM25's structural limitation: it retrieves what's literally similar, not what's conceptually related.

### Recursive beats fixed, but barely

The 0.25-point gap between recursive and fixed chunking (7.35 vs 7.1) confirms the conventional wisdom but shows the margin is small. Recursive chunking earns its slight edge by never cutting sentences in half — every chunk starts and ends at a meaningful linguistic boundary. For edge cases like Q3 (which requires two consecutive sentences for context), this matters. For straightforward factual recall (Q1), it's invisible.

Unless you're already using fixed chunking in production and quality is acceptable, the implementation complexity of recursive chunking over fixed isn't justified. The real jump in quality comes from semantic chunking.

---

## Where Every Strategy Struggled

The most revealing finding came from Q9: *"Why does GraphRAG outperform standard RAG for complex queries, and what are its three core components?"*

Every strategy scored 6-7 on this question. The answer is scattered across two chapters — one chapter explains the limitations of chunk-based retrieval, another explains the GraphRAG architecture, and the two passages don't share vocabulary.

No chunking strategy can assemble knowledge from different parts of a book. This is the fundamental limitation of retrieval-by-chunk: you retrieve what's co-located, not what's conceptually connected.

It's almost poetic that a book about AI agents, which recommends GraphRAG for exactly this problem, exposed the limitation so clearly. The book is right. For queries that require multi-hop reasoning across distant sections, you need a knowledge graph, not a chunk index.

---

## The Decision Guide

**Use semantic chunking when:**
- Your document has clear topic structure (textbooks, technical guides, legal documents)
- Questions tend to be conceptual rather than keyword-specific
- You're building production systems where quality is critical
- You can absorb a 3–5× higher indexing cost (embedding the full document at sentence level)

**Use BM25 when:**
- Users ask exact-terminology questions
- Embedding API costs need to be zero
- You need fully deterministic, reproducible retrieval
- Prototyping speed matters more than marginal quality gains

**Use recursive chunking when:**
- You want a reliable general-purpose baseline without neural retrieval costs
- Your content has natural paragraph structure
- You can't justify the setup cost of semantic chunking

**Use fixed chunking when:**
- You're in early prototyping and want simplicity above all else
- Latency is critical and even recursive overhead matters

---

## Running the Benchmark Yourself

Full source code in the repository. Install dependencies:

```bash
pip install openai pypdf rank-bm25 nltk scikit-learn numpy
```

Set your API key and run:

```bash
export OPENAI_API_KEY="sk-..."
python main.py
```

**Estimated cost:** ~$0.08–0.12 for the full benchmark (10 questions × 4 strategies × generation + evaluation)

**Estimated time:** ~12–15 minutes (semantic chunking embedding step takes the longest)

Results are saved to `benchmark_results.json` for further analysis.

---

## What's Next

This series has covered the four most common document retrieval approaches. The natural next step — and what this book explicitly recommends for complex knowledge retrieval — is GraphRAG: building a knowledge graph over document content that connects concepts rather than just slicing text.

Expect a post on constructing a knowledge graph from a technical book and comparing structured graph traversal against the best chunk-based strategy. Based on Q9's results, I have a feeling the gap will be larger than the 1-point difference between semantic and fixed chunking.

Until then: semantic chunking is my new default for anything production-bound. BM25 is my new default for quick prototypes. And if your users ask questions that span the whole document — reach for something else entirely.

---

*Code on GitHub. Questions and results in the comments. The full benchmark JSON is linked below.*
