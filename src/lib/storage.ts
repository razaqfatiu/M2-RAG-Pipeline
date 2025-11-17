import { promises as fs } from 'node:fs';
import path from 'node:path';
import type { KnowledgeBaseFile } from '../types.js';

export const saveKnowledgeBase = async (filePath: string, payload: KnowledgeBaseFile): Promise<void> => {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, JSON.stringify(payload, null, 2), 'utf-8');
};

export const loadKnowledgeBase = async (filePath: string): Promise<KnowledgeBaseFile | null> => {
  try {
    const raw = await fs.readFile(filePath, 'utf-8');
    return JSON.parse(raw) as KnowledgeBaseFile;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return null;
    }
    throw error;
  }
};
