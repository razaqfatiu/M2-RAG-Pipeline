import { chunkingConfig } from '../config.js';
import type { ChunkMetadata } from '../types.js';

export interface ChunkingOptions {
  chunkSize?: number;
  chunkOverlap?: number;
  minChunks?: number;
  sourceName?: string;
}

interface Paragraph {
  text: string;
  startLine: number;
  endLine: number;
}

const splitIntoParagraphs = (text: string): Paragraph[] => {
  const lines = text.split(/\r?\n/);
  const paragraphs: Paragraph[] = [];
  let buffer: string[] = [];
  let startLine = 1;

  const flush = (lineIndex: number) => {
    if (!buffer.length) {
      return;
    }
    const body = buffer.join('\n').trim();
    if (body) {
      paragraphs.push({
        text: body,
        startLine,
        endLine: lineIndex,
      });
    }
    buffer = [];
  };

  lines.forEach((line, index) => {
    if (!line.trim()) {
      flush(index + 1);
      startLine = index + 2;
      return;
    }
    if (!buffer.length) {
      startLine = index + 1;
    }
    buffer.push(line);
  });
  flush(lines.length);
  return paragraphs;
};

const regenerateFromSentences = (
  text: string,
  chunkTarget: number
): string[] => {
  const sentences = text.split(/(?<=[.!?])\s+/);
  const result: string[] = [];
  let current = '';
  const maxLength = Math.max(120, Math.floor(chunkTarget));

  sentences.forEach((sentence) => {
    if (!sentence.trim()) {
      return;
    }
    if ((current + ' ' + sentence).trim().length > maxLength && current) {
      result.push(current.trim());
      current = sentence.trim();
    } else {
      current = current ? `${current} ${sentence.trim()}` : sentence.trim();
    }
  });
  if (current) {
    result.push(current.trim());
  }
  return result;
};

const ensureMinimumChunks = (
  chunks: ChunkMetadata[],
  text: string,
  minChunks: number,
  chunkSize: number
): ChunkMetadata[] => {
  if (chunks.length >= minChunks) {
    return chunks;
  }

  const regenerated: ChunkMetadata[] = [];
  chunks.forEach((chunk) => {
    const parts = regenerateFromSentences(chunk.text, chunkSize / 2);
    parts.forEach((part, idx) => {
      regenerated.push({
        id: `${chunk.id}-s${idx + 1}`,
        text: part,
        source: chunk.source,
        startLine: chunk.startLine,
        endLine: chunk.endLine,
        tokenCount: part.split(/\s+/).length,
      });
    });
  });

  if (regenerated.length >= minChunks) {
    return regenerated;
  }

  const fallback: ChunkMetadata[] = [];
  const rawParts =
    text.match(
      new RegExp(`.{1,${Math.max(80, Math.floor(chunkSize / 3))}}`, 'g')
    ) ?? [];
  rawParts.forEach((part, idx) => {
    fallback.push({
      id: `fallback-${idx + 1}`,
      text: part.trim(),
      source: 'fallback',
      startLine: 0,
      endLine: 0,
      tokenCount: part.split(/\s+/).length,
    });
  });

  return fallback.length >= minChunks ? fallback : [...chunks, ...fallback];
};

export const chunkText = (
  text: string,
  options?: ChunkingOptions
): ChunkMetadata[] => {
  const chunkSize = options?.chunkSize ?? chunkingConfig.chunkSize;
  const chunkOverlap = options?.chunkOverlap ?? chunkingConfig.chunkOverlap;
  const minChunks = options?.minChunks ?? chunkingConfig.minChunks;
  const sourceName = options?.sourceName ?? 'faq_document.txt';

  const paragraphs = splitIntoParagraphs(text);
  const chunks: ChunkMetadata[] = [];

  let buffer: Paragraph[] = [];
  let runningLength = 0;
  let chunkIndex = 0;

  const commit = () => {
    if (!buffer.length) {
      return;
    }
    const combined = buffer.map((para) => para.text).join('\n\n');
    const tokens = combined.split(/\s+/).length;
    // chunks.push({
    //   id: `chunk-${++chunkIndex}`,
    //   text: combined.trim(),
    //   source: sourceName,
    //   startLine: buffer[0].startLine,
    //   endLine: buffer[buffer.length - 1].endLine,
    //   tokenCount: tokens,
    // });

    const firstPara = buffer[0];
    const lastPara = buffer[buffer.length - 1];
    chunks.push({
      id: `chunk-${++chunkIndex}`,
      text: combined.trim(),
      source: sourceName,
      startLine: firstPara!.startLine,
      endLine: lastPara!.endLine,
      tokenCount: tokens,
    });

    const overlapText =
      chunkOverlap > 0
        ? combined.slice(Math.max(0, combined.length - chunkOverlap)).trim()
        : '';
    //   buffer = overlapText
    //     ? [{ text: overlapText, startLine: buffer[buffer.length - 1].startLine, endLine: buffer[buffer.length - 1].endLine }]
    //     : [];
    //   runningLength = buffer.reduce((acc, para) => acc + para.text.length, 0);
    // };

    const lastBufferItem = buffer[buffer.length - 1];
    buffer =
      overlapText && lastBufferItem
        ? [
            {
              text: overlapText,
              startLine: lastBufferItem.startLine,
              endLine: lastBufferItem.endLine,
            },
          ]
        : [];
    runningLength = buffer.reduce((acc, para) => acc + para.text.length, 0);
  };

  paragraphs.forEach((para) => {
    const paragraphLength = para.text.length + 2;
    if (runningLength + paragraphLength > chunkSize && buffer.length) {
      commit();
    }
    buffer.push(para);
    runningLength += paragraphLength;
  });

  if (buffer.length) {
    commit();
  }

  return ensureMinimumChunks(chunks, text, minChunks, chunkSize);
};
