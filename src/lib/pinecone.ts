import type { AnnRetrievalMatch, ChunkRecord } from '../types.js';
import { pineconeConfig } from '../config.js';
import { ensurePineconeIndex, getPineconeIndex } from '../services/pineconeClient.js';

const namespaceWrapper = (index: ReturnType<typeof getPineconeIndex>) => {
  if (!index) {
    return null;
  }
  if (pineconeConfig.namespace) {
    return index.namespace(pineconeConfig.namespace);
  }
  return index;
};

export const syncPineconeVectors = async (chunks: ChunkRecord[]): Promise<number> => {
  if (!pineconeConfig.apiKey || !pineconeConfig.indexName) {
    return 0;
  }
  const dimension = pineconeConfig.dimension ?? chunks[0]?.embedding.length;
  if (!dimension) {
    throw new Error('Unable to determine embedding dimension for Pinecone index.');
  }
  await ensurePineconeIndex(dimension);
  const index = getPineconeIndex();
  if (!index) {
    return 0;
  }
  const target = namespaceWrapper(index);
  if (!target) {
    return 0;
  }

  const vectors = chunks.map((chunk) => ({
    id: chunk.id,
    values: chunk.embedding,
    metadata: {
      text: chunk.text,
      startLine: chunk.startLine,
      endLine: chunk.endLine,
      source: chunk.source,
    },
  }));

  const batchSize = 100;
  for (let i = 0; i < vectors.length; i += batchSize) {
    const slice = vectors.slice(i, i + batchSize);
    await target.upsert(slice);
  }
  return vectors.length;
};

export const annSearch = async (queryEmbedding: number[], topK: number): Promise<AnnRetrievalMatch[]> => {
  if (!pineconeConfig.apiKey || !pineconeConfig.indexName) {
    return [];
  }
  const index = getPineconeIndex();
  if (!index) {
    return [];
  }
  const target = namespaceWrapper(index);
  if (!target) {
    return [];
  }

  const response = await target.query({
    vector: queryEmbedding,
    topK,
    includeMetadata: true,
  });

  return (
    response.matches?.map((match) => {
      const payload: AnnRetrievalMatch = {
        id: match.id,
        score: match.score ?? 0,
        provider: 'pinecone',
      };
      const metadata = match.metadata as AnnRetrievalMatch['metadata'] | undefined;
      if (metadata) {
        payload.metadata = metadata;
      }
      return payload;
    }) ?? []
  );
};
