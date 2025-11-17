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
   - Automatically provisions a Pinecone serverless index (if missing) and upserts every vector + metadata row for ANN retrievals (`src/lib/pinecone.ts`, `src/services/pineconeClient.ts`).
   - CLI command: `npm run build:index` (executed via `tsx`).

4. **Hybrid Retrieval (`src/lib/vectorSearch.ts`)**
   - Tokenizes each chunk, builds TF-IDF-like lexical scores using the union of ANN + k-NN candidates.
   - Computes cosine similarity locally (exact k-NN) and fuses it with Pinecone ANN scores using `RAG_ANN_WEIGHT`.
   - Blends the combined vector score with lexical overlap using `RAG_VECTOR_WEIGHT`, emitting the full breakdown (lexical, ANN, k-NN) per chunk.

5. **Query Pipeline (`src/query.ts`)**
   - CLI accepts question, optional `--top-k`, `--evaluate`.
   - Embeds question, runs hybrid ranking, feeds top chunks to generator (`src/lib/generator.ts`).
   - Generator instructs LLM to cite chunks (e.g., `[chunk-4]`).
   - Optional evaluator (`src/lib/evaluator.ts`) produces 0–10 score when `--evaluate` is supplied.
   - Outputs JSON: `{ user_question, system_answer, chunks_related, quality_score? }`.

6. **Sample Outputs & Tests**
   - `outputs/sample_queries.json` demonstrates structure with hybrid metadata.
   - Vitest suite (`tests/test_core.ts`) checks chunk-count enforcement, runbook accuracy, and hybrid retrieval behavior.

- **TypeScript + `tsx` runner**: Keeps the project framework-free yet strongly typed, ensuring easy inspection and rapid CLI use without bundlers.
- **Paragraph chunking with overlap**: Balances semantic cohesion and context coverage; fallback splitting guarantees minimum chunk counts even with short docs (now expanded to 50 FAQ entries).
- **Hybrid retrieval**: Combines semantic embeddings with TF-IDF plus a dual-vector strategy (exact k-NN + Pinecone ANN) to avoid single-technique blind spots; weights configurable per deployment.
- **JSON + Pinecone storage**: JSON remains for reproducibility and offline analysis while Pinecone delivers low-latency ANN queries with automatic provisioning.
- **OpenRouter via `openai` SDK**: Leverages a familiar client while keeping model/provider choices flexible through environment variables.
- **Evaluator agent**: Optional scoring fosters automated QA and can power CI gates or regression dashboards.

## Setup & Execution Summary
1. `cp .env.example .env`, set `OPENROUTER_API_KEY` and optionally adjust `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_VECTOR_WEIGHT`.
2. `npm install` (dependencies: `openai`, `dotenv`, tooling: `typescript`, `tsx`, `vitest`).
3. `npm run build:index` to build `data/index.json` **and** upsert vectors into Pinecone (requires Pinecone credentials).
4. `npm run query -- "Your question" [--top-k=5] [--evaluate]` to run full RAG flow; outputs JSON in stdout (ANN + k-NN + lexical scores).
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
- Scale beyond Pinecone serverless by adding sharded namespaces or introducing read replicas if the corpus grows significantly.
- Integrate streaming UI or API wrapper for chat interfaces.
- Swap the TF-IDF lexical layer for BM25 or integrate rerankers to improve long-form query fidelity.
- Optionally adopt LangChain or other orchestration frameworks if multi-hop agents or tool chains become necessary.
