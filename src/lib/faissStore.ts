import { promises as fs } from 'node:fs';
import path from 'node:path';
import type { AnnRetrievalMatch, ChunkRecord } from '../types.js';
import { vectorProviderConfig } from '../config.js';
import { cosineSimilarity } from './vectorSearch.js';

interface StoredVector {
  id: string;
  values: number[];
  metadata: {
    text: string;
    startLine: number;
    endLine: number;
    source?: string;
  };
}

interface FaissIndexFile {
  dimension: number;
  vectors: StoredVector[];
  updatedAt: string;
}

const resolveIndexPath = (filePath?: string) => filePath ?? vectorProviderConfig.faissIndexPath;

export const saveFaissIndex = async (chunks: ChunkRecord[], filePath?: string): Promise<number> => {
  if (!chunks.length) {
    return 0;
  }
  const targetPath = resolveIndexPath(filePath);
  await fs.mkdir(path.dirname(targetPath), { recursive: true });
  const dimension = chunks[0]?.embedding.length ?? 0;
  if (dimension === 0) {
    throw new Error('Unable to determine embedding dimension for FAISS index.');
  }
  const payload: FaissIndexFile = {
    dimension,
    updatedAt: new Date().toISOString(),
    vectors: chunks.map((chunk) => ({
      id: chunk.id,
      values: chunk.embedding,
      metadata: {
        text: chunk.text,
        startLine: chunk.startLine,
        endLine: chunk.endLine,
        source: chunk.source,
      },
    })),
  };
  await fs.writeFile(targetPath, JSON.stringify(payload), 'utf-8');
  return payload.vectors.length;
};

const normalizeCosineScore = (score: number) => {
  if (!Number.isFinite(score)) {
    return 0;
  }
  const bounded = Math.max(-1, Math.min(1, score));
  return (bounded + 1) / 2;
};

export const searchFaissIndex = async (
  queryEmbedding: number[],
  topK: number,
  filePath?: string,
): Promise<AnnRetrievalMatch[]> => {
  const targetPath = resolveIndexPath(filePath);
  let raw: string;
  try {
    raw = await fs.readFile(targetPath, 'utf-8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return [];
    }
    throw error;
  }

  const payload = JSON.parse(raw) as FaissIndexFile;
  if (!payload.vectors?.length) {
    return [];
  }

  const matches = payload.vectors.map((vector) => {
    const score = cosineSimilarity(queryEmbedding, vector.values);
    return {
      id: vector.id,
      score: normalizeCosineScore(score),
      metadata: vector.metadata,
      provider: 'faiss' as const,
    };
  });

  return matches
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
};
