import { openRouterConfig } from '../config.js';
import { getOpenRouterClient } from '../services/openrouterClient.js';

const BATCH_SIZE = 16;

export const embedTexts = async (texts: string[]): Promise<number[][]> => {
  if (!texts.length) {
    return [];
  }

  const client = getOpenRouterClient();
  const embeddings: number[][] = [];

  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const batch = texts.slice(i, i + BATCH_SIZE);
    const response = await client.embeddings.create({
      model: openRouterConfig.embedModel,
      input: batch,
    });

    const ordered = response.data.sort((a, b) => a.index - b.index);
    ordered.forEach((item) => {
      embeddings.push([...item.embedding]);
    });
  }

  return embeddings;
};

export const embedSingleText = async (text: string): Promise<number[]> => {
  const [embedding] = await embedTexts([text]);
  if (!embedding) {
    throw new Error('Failed to compute embedding');
  }
  return embedding;
};
