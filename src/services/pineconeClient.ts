import { Pinecone } from '@pinecone-database/pinecone';
import type { ServerlessSpecCloudEnum } from '@pinecone-database/pinecone';
import { pineconeConfig } from '../config.js';

let pinecone: Pinecone | null = null;

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export const getPineconeClient = (): Pinecone | null => {
  if (!pineconeConfig.apiKey) {
    return null;
  }
  if (pinecone) {
    return pinecone;
  }
  pinecone = new Pinecone({ apiKey: pineconeConfig.apiKey });
  return pinecone;
};

export const ensurePineconeIndex = async (dimension: number): Promise<boolean> => {
  if (!pineconeConfig.apiKey || !pineconeConfig.indexName) {
    return false;
  }

  const client = getPineconeClient();
  if (!client) {
    return false;
  }

  const existing = await client.listIndexes();
  const indexExists = existing.indexes?.some((idx) => idx.name === pineconeConfig.indexName);
  if (!indexExists) {
    await client.createIndex({
      name: pineconeConfig.indexName,
      dimension,
      metric: 'cosine',
      spec: {
        serverless: {
          cloud: pineconeConfig.cloud as ServerlessSpecCloudEnum,
          region: pineconeConfig.region,
        },
      },
    });
  }

  for (let attempt = 0; attempt < 30; attempt += 1) {
    const description = await client.describeIndex(pineconeConfig.indexName);
    if (description.status?.ready) {
      return true;
    }
    await delay(2000);
  }
  throw new Error(`Pinecone index ${pineconeConfig.indexName} is not ready. Try again later.`);
};

export const getPineconeIndex = () => {
  const client = getPineconeClient();
  if (!client || !pineconeConfig.indexName) {
    return null;
  }
  return client.index(pineconeConfig.indexName);
};
