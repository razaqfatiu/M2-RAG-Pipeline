import { FaissStore } from '@langchain/community/vectorstores/faiss';
import type { Document } from '@langchain/core/documents';
import type { OpenAIEmbeddings } from '@langchain/openai';
import { vectorProviderConfig } from '../config.js';

const resolveDirectory = (directory?: string): string => directory ?? vectorProviderConfig.faissIndexPath;

export const saveFaissStore = async (
  documents: Document[],
  embeddings: OpenAIEmbeddings,
  directory?: string,
): Promise<number> => {
  if (!documents.length) {
    return 0;
  }
  const targetDir = resolveDirectory(directory);
  const store = await FaissStore.fromDocuments(documents, embeddings);
  await store.save(targetDir);
  return store.index.ntotal();
};

export const loadFaissStore = async (
  embeddings: OpenAIEmbeddings,
  directory?: string,
): Promise<FaissStore | null> => {
  const targetDir = resolveDirectory(directory);
  try {
    return await FaissStore.load(targetDir, embeddings);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return null;
    }
    throw error;
  }
};
