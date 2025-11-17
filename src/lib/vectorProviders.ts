import type { AnnRetrievalMatch, ChunkRecord } from '../types.js';
import { vectorProviderConfig } from '../config.js';
import { syncPineconeVectors, annSearch as pineconeSearch } from './pinecone.js';
import { saveFaissIndex, searchFaissIndex } from './faissStore.js';

export type VectorProviderName = 'pinecone' | 'faiss';

const providers = vectorProviderConfig.providers;

export const syncVectorProviders = async (chunks: ChunkRecord[]): Promise<Array<{ provider: VectorProviderName; count: number }>> => {
  const results: Array<{ provider: VectorProviderName; count: number }> = [];
  for (const provider of providers) {
    if (provider === 'pinecone') {
      const count = await syncPineconeVectors(chunks);
      if (count > 0) {
        results.push({ provider, count });
      }
      continue;
    }
    if (provider === 'faiss') {
      const count = await saveFaissIndex(chunks);
      if (count > 0) {
        results.push({ provider, count });
      }
      continue;
    }
  }
  return results;
};

export const queryVectorProviders = async (
  queryEmbedding: number[],
  topK: number,
): Promise<AnnRetrievalMatch[]> => {
  const matches: AnnRetrievalMatch[] = [];
  for (const provider of providers) {
    if (provider === 'pinecone') {
      const pineconeMatches = await pineconeSearch(queryEmbedding, topK);
      pineconeMatches.forEach((match) => {
        if (!match.provider) {
          match.provider = 'pinecone';
        }
      });
      matches.push(...pineconeMatches);
      continue;
    }
    if (provider === 'faiss') {
      const faissMatches = await searchFaissIndex(queryEmbedding, topK);
      matches.push(...faissMatches);
    }
  }
  return matches;
};
