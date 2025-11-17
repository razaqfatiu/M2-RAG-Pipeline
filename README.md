# Andela Nexus FAQ RAG Pipeline

Mini Retrieval-Augmented Generation (RAG) workflow that turns a plain-text FAQ document into an indexed knowledge base and answers questions via OpenRouter-hosted models.

## Requirements
- Node.js 20+
- npm
- OpenRouter API key with access to embedding + chat models supported by the `openai` SDK

## Setup
1. `cp .env.example .env` and populate `OPENROUTER_API_KEY`. Update model names if you prefer different providers.
2. `npm install`
3. (Optional) tweak chunking/search knobs in `.env` (e.g., `CHUNK_SIZE`, `RAG_TOP_K`, `RAG_VECTOR_WEIGHT`).

## Data Pipeline (`src/build_index.ts`)
Run `npm run build:index` to:
- Load `data/faq_document.txt`
- Chunk paragraphs with overlap into **≥30** segments
- Generate embeddings via `openai` SDK with the OpenRouter base URL
- Persist `data/index.json` containing chunk metadata + vectors

Key design choices:
- **Chunking**: paragraph-aware with character limits, overlap, and fallback sentence splitting to guarantee coverage and maintain semantic cohesion.
- **Storage**: JSON on disk for portability and inspection.
- **Embeddings**: default `text-embedding-3-large` (changeable via env) to balance accuracy + cost.

## Query Pipeline (`src/query.ts`)
Run `npm run query -- "What is the SLA for incidents?" [--top-k=5] [--evaluate]` to:
1. Embed the user question
2. Perform **hybrid retrieval** combining cosine similarity with a TF-IDF lexical signal (weight controlled by `RAG_VECTOR_WEIGHT`)
3. Build an LLM prompt with retrieved context
4. Return JSON `{ user_question, system_answer, chunks_related, quality_score? }`

Each item in `chunks_related` contains the hybrid score plus the raw vector + normalized lexical contributions for transparency. `--evaluate` triggers a second LLM call scoring the response 0–10 (`quality_score`).

## Sample Output
See `outputs/sample_queries.json` for three worked examples demonstrating structure and grounding.

## Tests & QA
- `npm test` runs Vitest coverage (see `tests/test_core.ts`) ensuring the chunker honors the minimum-count constraint and documenting operational runbooks.
- `npm run lint` executes type-checking.

## Project Structure
```
data/               // Source FAQ and generated index
outputs/            // Example query logs
src/                // Chunking, embedding, retrieval, evaluator modules
  build_index.ts    // Data ingestion + index builder
  query.ts          // Query/retrieval + generation pipeline
tests/              // Vitest documentation + sanity checks
.env.example        // Required environment variables
```

## Technical Notes
- **Hybrid Retrieval**: cosine similarity blended with TF-IDF lexical overlap (configurable weight) to avoid over-reliance on embeddings; swap TF-IDF stage for BM25/ANN as needed.
- **Generation Prompt**: instructs the LLM to cite chunk ids so support teams can audit responses.
- **Evaluator Agent**: optional scoring step (same or custom model) for automated QA feedback loops.

## Limitations & Next Steps
- JSON file store is single-process; replace with a vector DB for multi-user workloads.
- No streaming UI—scripts run in CLI form. Wrap into an API or chat surface as needed.
- Security inherits from OpenRouter credentials; rotate keys and restrict roles before production.
