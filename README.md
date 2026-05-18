# RAG Chunking Strategy Benchmark

Compares four retrieval approaches on a 355-page technical book:

| Strategy | Description |
|----------|-------------|
| Fixed Chunking | Sliding window over characters (512 chars, 64 overlap) |
| Recursive Chunking | Split on natural boundaries — paragraphs → sentences → words |
| Semantic Chunking | Embed sentences, split where topic similarity drops sharply |
| BM25 (Vectorless) | Keyword-based retrieval — no embeddings, no vector DB |

Each strategy is evaluated on 10 questions spanning factual recall, multi-hop reasoning, and conceptual understanding. Answers are scored by an LLM judge on Faithfulness (0–10) and Relevance (0–10).

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
python main.py
```

**Estimated cost:** ~$0.08–0.12  
**Estimated time:** ~12–15 minutes

## Output

- Terminal: comparison table with per-question scores and a winner declaration  
- `benchmark_results.json`: full Q&A and scores for all strategies  
- `chunking_vs_vectorless.png`: DALL-E 3 comparison image (generated at end of run)

## Requirements

- Python 3.9+
- OpenAI API key

## How It Works

```
PDF text (799K chars)
       │
  ┌────┼─────┬────────────┐
  ▼    ▼     ▼            ▼
Fixed  Rec  Semantic    BM25
               │
     Retrieve top-5 chunks per question
               │
         Generate answer (gpt-4o-mini)
               │
         Score answer (LLM judge)
               │
         Print comparison report
```

## Series

This benchmark is part of a blog series on RAG chunking strategies.

- Part 1 — Fixed Chunking
- Part 2 — Recursive Chunking  
- Part 3 — Semantic Chunking + Full Comparison (this repo)
