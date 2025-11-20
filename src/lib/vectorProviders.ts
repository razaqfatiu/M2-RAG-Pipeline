import type { Document } from '@langchain/core/documents';
import type { OpenAIEmbeddings } from '@langchain/openai';
import { PineconeStore } from '@langchain/pinecone';
import { vectorProviderConfig, pineconeConfig } from '../config.js';
import { saveFaissStore, loadFaissStore } from './faissStore.js';
import { ensurePineconeIndex, getPineconeIndex } from '../services/pineconeClient.js';
import type { AnnRetrievalMatch } from '../types.js';

type PineconeStoreArgs = Parameters<(typeof PineconeStore)['fromDocuments']>[2];

const providers = vectorProviderConfig.providers;

const normalizeDistance = (distance: number): number => {
  if (!Number.isFinite(distance)) {
    return 0;
  }
  const bounded = Math.max(0, distance);
  return 1 / (1 + bounded);
};

const formatMatch = (
  doc: Document,
  score: number,
  provider: 'faiss' | 'pinecone',
): AnnRetrievalMatch | null => {
  const chunkId =
    (doc.metadata.chunk_id as string) ??
    (doc.metadata.id as string) ??
    (doc.metadata.chunkId as string) ??
    doc.id;

  if (!chunkId) {
    return null;
  }

  const match: AnnRetrievalMatch = {
    id: chunkId,
    score,
    provider,
    metadata: {
      text: doc.pageContent,
      startLine: Number(doc.metadata.startLine) || 0,
      endLine: Number(doc.metadata.endLine) || 0,
    },
  };
  if (doc.metadata.source) {
    match.metadata.source = doc.metadata.source as string;
  }
  return match;
};

export const syncVectorProviders = async (
  documents: Document[],
  embeddings: OpenAIEmbeddings,
): Promise<Array<{ provider: 'faiss' | 'pinecone'; count: number }>> => {
  const results: Array<{ provider: 'faiss' | 'pinecone'; count: number }> = [];
  for (const provider of providers) {
    if (provider === 'faiss') {
      const count = await saveFaissStore(documents, embeddings);
      if (count > 0) {
        results.push({ provider, count });
      }
      continue;
    }
    if (provider === 'pinecone') {
      if (!pineconeConfig.apiKey || !pineconeConfig.indexName) {
        continue;
      }
      const sampleEmbedding = await embeddings.embedQuery(documents[0]?.pageContent ?? 'sample');
      await ensurePineconeIndex(sampleEmbedding.length);
      const index = getPineconeIndex();
      if (!index) {
        continue;
      }
      const namespace = pineconeConfig.namespace || undefined;
      if (namespace) {
        await index.namespace(namespace).deleteAll();
      } else {
        await index.deleteAll();
      }
      const storeParams: PineconeStoreArgs = {
        pineconeIndex: index,
      };
      if (namespace) {
        storeParams.namespace = namespace;
      }
      await PineconeStore.fromDocuments(documents, embeddings, storeParams);
      results.push({ provider, count: documents.length });
    }
  }
  return results;
};

export const queryVectorProviders = async (
  question: string,
  topK: number,
  embeddings: OpenAIEmbeddings,
): Promise<AnnRetrievalMatch[]> => {
  const matches: AnnRetrievalMatch[] = [];
  for (const provider of providers) {
    if (provider === 'faiss') {
      const store = await loadFaissStore(embeddings);
      if (!store) {
        continue;
      }
      const results = await store.similaritySearchWithScore(question, topK);
      results.forEach(([doc, distance]) => {
        const formatted = formatMatch(doc, Number(normalizeDistance(distance).toFixed(4)), 'faiss');
        if (formatted) {
          matches.push(formatted);
        }
      });
      continue;
    }
    if (provider === 'pinecone') {
      if (!pineconeConfig.apiKey || !pineconeConfig.indexName) {
        continue;
      }
      const index = getPineconeIndex();
      if (!index) {
        continue;
      }
      const storeParams: Parameters<(typeof PineconeStore)['fromExistingIndex']>[1] = {
        pineconeIndex: index,
      };
      if (pineconeConfig.namespace) {
        storeParams.namespace = pineconeConfig.namespace;
      }
      const store = await PineconeStore.fromExistingIndex(embeddings, storeParams);
      const results = await store.similaritySearchWithScore(question, topK);
      results.forEach(([doc, distance]) => {
        const formatted = formatMatch(
          doc,
          Number(normalizeDistance(distance).toFixed(4)),
          'pinecone',
        );
        if (formatted) {
          matches.push(formatted);
        }
      });
    }
  }
  return matches;
};
