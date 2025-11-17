# Andela Nexus FAQ RAG Pipeline – Technical Report

## Overview
This project builds an end-to-end Retrieval-Augmented Generation (RAG) workflow in TypeScript for Andela's Nexus FAQ. It ingests a plain text FAQ, applies robust chunking, generates embeddings via OpenRouter-compatible models, stores the index on disk, and exposes a hybrid semantic + lexical retrieval layer backed by an LLM-powered generation step. Optional auto-evaluation scores answers 0–10 for QA.

## Architecture & Flow
1. **Configuration (`src/config.ts`)**
   - Loads `.env` values (OpenRouter settings, chunk parameters, retrieval weights).
   - Normalizes numeric knobs: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_VECTOR_WEIGHT` (0–1).
   - Paths for source FAQ (`data/faq_document.txt`) and generated index (`data/index.json`).

2. **Document Chunking (`src/lib/chunking.ts`)**
   - Paragraph-aware splitter retaining source line numbers.
   - Enforces min 30 chunks with overlap to avoid context loss.
   - Fallback sentence/character splitting ensures coverage for small docs.

3. **Embedding Pipeline (`src/build_index.ts`)**
   - Reads FAQ, produces chunk metadata, generates embeddings via `openai` SDK pointing at OpenRouter (`src/lib/embedder.ts`).
   - Persists structured JSON (`KnowledgeBaseFile`) with metadata and vectors using `src/lib/storage.ts`.
   - CLI command: `npm run build:index` (executed via `tsx`).

4. **Hybrid Retrieval (`src/lib/vectorSearch.ts`)**
   - Tokenizes each chunk, builds TF-IDF-like lexical scores.
   - Computes cosine similarity between question embedding and chunk embeddings.
   - Normalizes lexical + vector scores; blends them using `RAG_VECTOR_WEIGHT` (default 0.65) to produce deterministic hybrid ranking.
   - Returns per-chunk hybrid score plus individual lexical/vector contributions for transparency.

5. **Query Pipeline (`src/query.ts`)**
   - CLI accepts question, optional `--top-k`, `--evaluate`.
   - Embeds question, runs hybrid ranking, feeds top chunks to generator (`src/lib/generator.ts`).
   - Generator instructs LLM to cite chunks (e.g., `[chunk-4]`).
   - Optional evaluator (`src/lib/evaluator.ts`) produces 0–10 score when `--evaluate` is supplied.
   - Outputs JSON: `{ user_question, system_answer, chunks_related, quality_score? }`.

6. **Sample Outputs & Tests**
   - `outputs/sample_queries.json` demonstrates structure with hybrid metadata.
   - Vitest suite (`tests/test_core.ts`) checks chunk-count enforcement, runbook accuracy, and hybrid retrieval behavior.

## Key Technical Decisions & Justifications
- **TypeScript + `tsx` runner**: Keeps the project framework-free yet strongly typed, ensuring easy inspection and rapid CLI use without bundlers.
- **Paragraph chunking with overlap**: Balances semantic cohesion and context coverage; fallback splitting guarantees minimum chunk counts even with short docs.
- **Hybrid retrieval**: Combines semantic embeddings with TF-IDF to prevent purely vector-driven misses, particularly for domain-specific terminology; weight configurable per deployment.
- **JSON storage**: Simple, transparent artifact for RAG experimentation, enabling version control and quick auditing before migrating to vector databases.
- **OpenRouter via `openai` SDK**: Leverages a familiar client while keeping model/provider choices flexible through environment variables.
- **Evaluator agent**: Optional scoring fosters automated QA and can power CI gates or regression dashboards.

## Setup & Execution Summary
1. `cp .env.example .env`, set `OPENROUTER_API_KEY` and optionally adjust `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_VECTOR_WEIGHT`.
2. `npm install` (dependencies: `openai`, `dotenv`, tooling: `typescript`, `tsx`, `ts-node`, `vitest`).
3. `npm run build:index` to build `data/index.json` (must have API key for embeddings).
4. `npm run query -- "Your question" [--top-k=5] [--evaluate]` to run full RAG flow; outputs JSON in stdout.
5. `npm test` for validation; `npm run lint` for type checking.

## Files of Interest
- `src/build_index.ts`: document ingestion + embedding.
- `src/query.ts`: CLI orchestrator (retrieval + generation + optional evaluation).
- `src/lib/chunking.ts`, `embedder.ts`, `vectorSearch.ts`, `generator.ts`, `evaluator.ts`, `storage.ts`: modular utilities.
- `data/faq_document.txt`: source FAQ corpus.
- `outputs/sample_queries.json`: reference outputs.
- `.env.example`: env template.
- `README.md`: usage + design documentation.

## Future Considerations
- Swap JSON storage for a vector database (e.g., Pinecone, Chroma) for concurrent access.
- Integrate streaming UI or API wrapper for chat interfaces.
- Consider BM25 or ANN retrievers for larger corpora; the hybrid interface simplifies swapping components.
- Optionally adopt LangChain or other frameworks if orchestration complexity increases.
