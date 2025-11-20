import { promises as fs } from 'node:fs';
import path from 'node:path';
import { Document } from '@langchain/core/documents';
import { chunkText } from './lib/chunking.js';
import { saveKnowledgeBase } from './lib/storage.js';
import { chunkingConfig, openRouterConfig, paths } from './config.js';
import { syncVectorProviders } from './lib/vectorProviders.js';
import type { ChunkMetadata, KnowledgeBaseFile } from './types.js';
import { createEmbeddingsClient } from './lib/langchainClient.js';

const main = async (): Promise<void> => {
  const documentExists = await fs
    .access(paths.sourceDocument)
    .then(() => true)
    .catch(() => false);

  if (!documentExists) {
    throw new Error(`Source document missing at ${paths.sourceDocument}`);
  }

  const rawDocument = await fs.readFile(paths.sourceDocument, 'utf-8');
  const baseChunks = chunkText(rawDocument, {
    sourceName: path.basename(paths.sourceDocument),
  });

  if (baseChunks.length < chunkingConfig.minChunks) {
    throw new Error(
      `Chunking produced fewer than ${chunkingConfig.minChunks} chunks. Check the source document.`,
    );
  }

  const chunks: ChunkMetadata[] = baseChunks.map((chunk, index) => ({
    ...chunk,
    id: `chunk-${index + 1}`,
  }));

  const payload: KnowledgeBaseFile = {
    metadata: {
      createdAt: new Date().toISOString(),
      documentSource: path.relative(process.cwd(), paths.sourceDocument),
      chunkStrategy: `paragraph-merge-${chunkingConfig.chunkSize}-overlap-${chunkingConfig.chunkOverlap}`,
      totalChunks: chunks.length,
      embeddingModel: openRouterConfig.embedModel,
    },
    chunks,
  };

  await saveKnowledgeBase(paths.indexFile, payload);
  console.log(`Knowledge base stored at ${paths.indexFile}`);

  const documents = chunks.map(
    (chunk) =>
      new Document({
        pageContent: chunk.text,
        metadata: {
          chunk_id: chunk.id,
          source: chunk.source,
          startLine: chunk.startLine,
          endLine: chunk.endLine,
        },
      }),
  );

  const embeddings = createEmbeddingsClient();

  try {
    const summaries = await syncVectorProviders(documents, embeddings);
    if (!summaries.length) {
      console.log('Vector provider sync skipped (no providers configured).');
    } else {
      summaries.forEach((summary) => {
        console.log(`Synced ${summary.count} vectors to ${summary.provider} provider.`);
      });
    }
  } catch (providerError) {
    console.warn('Failed to sync vector providers:', providerError);
  }
};

main().catch((error) => {
  console.error('Failed to build knowledge base:', error);
  process.exitCode = 1;
});
