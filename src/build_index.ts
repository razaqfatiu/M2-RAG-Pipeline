import { promises as fs } from 'node:fs';
import path from 'node:path';
import { chunkText } from './lib/chunking.js';
import { embedTexts } from './lib/embedder.js';
import { saveKnowledgeBase } from './lib/storage.js';
import { chunkingConfig, openRouterConfig, paths } from './config.js';
import { syncVectorProviders } from './lib/vectorProviders.js';
import type { ChunkRecord, KnowledgeBaseFile } from './types.js';

const main = async (): Promise<void> => {
  const documentExists = await fs
    .access(paths.sourceDocument)
    .then(() => true)
    .catch(() => false);

  if (!documentExists) {
    throw new Error(`Source document missing at ${paths.sourceDocument}`);
  }

  const rawDocument = await fs.readFile(paths.sourceDocument, 'utf-8');
  const chunks = chunkText(rawDocument, {
    sourceName: path.basename(paths.sourceDocument),
  });

  if (chunks.length < chunkingConfig.minChunks) {
    throw new Error(
      `Chunking produced fewer than ${chunkingConfig.minChunks} chunks. Check the source document.`
    );
  }

  console.log(`Creating embeddings for ${chunks.length} chunks...`);
  const embeddings = await embedTexts(chunks.map((chunk) => chunk.text));

  if (embeddings.length !== chunks.length) {
    throw new Error('Embedding count mismatch.');
  }

  const chunkRecords: ChunkRecord[] = chunks.map((chunk, index) => {
    const embedding = embeddings[index];
    if (!embedding) {
      throw new Error(`Missing embedding for chunk ${index + 1}`);
    }
    return {
      ...chunk,
      id: `chunk-${index + 1}`,
      embedding,
    };
  });

  const payload: KnowledgeBaseFile = {
    metadata: {
      createdAt: new Date().toISOString(),
      documentSource: path.relative(process.cwd(), paths.sourceDocument),
      chunkStrategy: `paragraph-merge-${chunkingConfig.chunkSize}-overlap-${chunkingConfig.chunkOverlap}`,
      totalChunks: chunkRecords.length,
      embeddingModel: openRouterConfig.embedModel,
    },
    chunks: chunkRecords,
  };

  await saveKnowledgeBase(paths.indexFile, payload);
  console.log(`Knowledge base stored at ${paths.indexFile}`);

  try {
    const summaries = await syncVectorProviders(chunkRecords);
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
