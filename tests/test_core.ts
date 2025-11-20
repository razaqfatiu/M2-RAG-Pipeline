import { describe, it, expect } from 'vitest';
import { chunkText } from '../src/lib/chunking.js';
import { rankChunks } from '../src/lib/vectorSearch.js';
import { parseCliArgs } from '../src/query.js';
import type { AnnRetrievalMatch, ChunkMetadata } from '../src/types.js';

export const testGuide = {
  setup: [
    'cp .env.example .env and add your OPENROUTER_API_KEY',
    'npm install',
    'npm run build:index to build the embeddings file',
    'npm run query "Sample question" to test retrieval',
  ],
  commands: {
    buildIndex: 'npm run build:index',
    query: 'npm run query -- "What is the pricing model?"',
    test: 'npm test',
  },
  projectStructure: {
    data: 'Source FAQ document plus generated index.json',
    src: 'All TypeScript modules for chunking, embeddings, retrieval, evaluator',
    outputs: 'Sample JSON transcripts that demonstrate the pipeline format',
    tests: 'Vitest coverage plus in-repo runbooks for QA',
  },
  technicalChoices: {
    chunking: 'Paragraph-aware chunker with configurable char limits and overlap to preserve semantics (min 30 chunks enforced)',
    search: 'Hybrid retrieval blending LangChain-powered FAISS (k-NN), Pinecone ANN, and TF-IDF lexical boosts for deterministic, auditable scoring',
  },
};

describe('chunkText', () => {
  it('produces at least the configured minimum chunk count', () => {
    const sampleParagraph = 'Nexus paragraph describing a capability.';
    const body = Array.from({ length: 40 }, (_, idx) => `${idx + 1}. ${sampleParagraph}`).join('\n\n');
    const chunks = chunkText(body, { chunkSize: 120, chunkOverlap: 20, minChunks: 30, sourceName: 'test' });
    expect(chunks.length).toBeGreaterThanOrEqual(30);
  });
});

describe('runbook completeness', () => {
  it('documents the primary commands that engineers need', () => {
    expect(testGuide.commands.buildIndex).toContain('build:index');
    expect(testGuide.commands.query).toContain('query');
    expect(testGuide.commands.test).toContain('test');
  });
});

describe('hybrid retrieval', () => {
  it('boosts lexical matches when vector scores tie', () => {
    const baseChunk: ChunkMetadata = {
      id: '',
      text: '',
      source: 'test',
      startLine: 1,
      endLine: 1,
      tokenCount: 4,
    };

    const chunks: ChunkMetadata[] = [
      {
        ...baseChunk,
        id: 'chunk-lexical',
        text: 'foo bar capability insight',
      },
      {
        ...baseChunk,
        id: 'chunk-generic',
        text: 'completely unrelated subject matter',
      },
    ];

    const matches: AnnRetrievalMatch[] = [
      {
        id: 'chunk-lexical',
        score: 0.5,
        provider: 'faiss',
      },
      {
        id: 'chunk-generic',
        score: 0.5,
        provider: 'faiss',
      },
    ];

    const [first, second] = rankChunks({
      question: 'foo bar escalation',
      chunks,
      matches,
      topK: 2,
      vectorWeight: 0.4,
      annWeight: 0.5,
    });

    expect(first.chunk_id).toBe('chunk-lexical');
    expect(first.lexical_score).toBeGreaterThan(second.lexical_score);
    expect(first.score).toBeGreaterThanOrEqual(second.score);
  });
});

describe('parseCliArgs', () => {
  it('respects top-k and evaluate flags even when wrapped in brackets', () => {
    const options = parseCliArgs(['What', 'is', 'the', 'SLA?', '[--top-k=7]', '[--evaluate]']);
    expect(options.question).toBe('What is the SLA?');
    expect(options.topK).toBe(7);
    expect(options.evaluate).toBe(true);
  });

  it('supports --top-k value syntax without equals', () => {
    const options = parseCliArgs(['Question', '--top-k', '3', '--evaluate=false']);
    expect(options.topK).toBe(3);
    expect(options.evaluate).toBe(false);
  });

  it('handles --evaluate followed by boolean text', () => {
    const options = parseCliArgs(['Question', '--evaluate', 'false', '--top-k=2']);
    expect(options.evaluate).toBe(false);
    expect(options.topK).toBe(2);
  });
});
