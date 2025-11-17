import type { ChunkRecord, RetrievalResult } from '../types.js';

const tokenize = (text: string): string[] =>
  text
    .toLowerCase()
    .replace(/[^a-z0-9\s]+/g, ' ')
    .split(/\s+/)
    .filter(Boolean);

const buildTermFrequency = (tokens: string[]): Record<string, number> =>
  tokens.reduce<Record<string, number>>((acc, token) => {
    acc[token] = (acc[token] ?? 0) + 1;
    return acc;
  }, {});

export const cosineSimilarity = (a: number[], b: number[]): number => {
  if (a.length !== b.length) {
    throw new Error('Embedding dimensions do not match');
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const aVal = a[i];
    const bVal = b[i];
    if (aVal !== undefined && bVal !== undefined) {
      dot += aVal * bVal;
      normA += aVal * aVal;
      normB += bVal * bVal;
    }
  }
  if (!normA || !normB) {
    return 0;
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
};

interface RankChunksParams {
  queryEmbedding: number[];
  queryText: string;
  chunks: ChunkRecord[];
  topK: number;
  vectorWeight?: number;
}

export const rankChunks = ({
  queryEmbedding,
  queryText,
  chunks,
  topK,
  vectorWeight = 0.65,
}: RankChunksParams): RetrievalResult[] => {
  const chunkLexicalData = chunks.map((chunk) => {
    const tokens = tokenize(chunk.text);
    return {
      chunk,
      tokens,
      termFrequency: buildTermFrequency(tokens),
      uniqueTokens: new Set(tokens),
    };
  });

  const docFrequency = new Map<string, number>();
  chunkLexicalData.forEach((data) => {
    data.uniqueTokens.forEach((token) => {
      docFrequency.set(token, (docFrequency.get(token) ?? 0) + 1);
    });
  });

  const queryTokens = tokenize(queryText);
  const queryTermFrequency = buildTermFrequency(queryTokens);
  const totalDocs = chunkLexicalData.length || 1;

  const lexicalScores = chunkLexicalData.map(({ chunk, tokens, termFrequency }) => {
    let score = 0;
    const tokenLength = tokens.length || 1;
    Object.entries(queryTermFrequency).forEach(([term, qFreq]) => {
      const chunkFreq = termFrequency[term];
      if (!chunkFreq) {
        return;
      }
      const docFreq = docFrequency.get(term) ?? 1;
      const idf = Math.log(1 + totalDocs / docFreq);
      const tf = chunkFreq / tokenLength;
      score += qFreq * tf * idf;
    });
    return {
      chunk,
      lexicalScore: score,
    };
  });

  const maxLexicalScore = lexicalScores.reduce((max, item) => Math.max(max, item.lexicalScore), 0);

  const scored = lexicalScores.map(({ chunk, lexicalScore }) => {
    const vectorScore = cosineSimilarity(queryEmbedding, chunk.embedding);
    const lexicalNorm = maxLexicalScore ? lexicalScore / maxLexicalScore : 0;
    const vectorNorm = (vectorScore + 1) / 2;
    const finalScore = vectorWeight * vectorNorm + (1 - vectorWeight) * lexicalNorm;
    return {
      chunk,
      hybridScore: finalScore,
      vectorScore,
      lexicalScore: lexicalNorm,
    };
  });

  return scored
    .sort((a, b) => b.hybridScore - a.hybridScore)
    .slice(0, topK)
    .map(({ chunk, hybridScore, vectorScore, lexicalScore }) => ({
      chunk_id: chunk.id,
      text: chunk.text,
      score: Number(hybridScore.toFixed(4)),
      vector_score: Number(vectorScore.toFixed(4)),
      lexical_score: Number(lexicalScore.toFixed(4)),
      startLine: chunk.startLine,
      endLine: chunk.endLine,
    }));
};
