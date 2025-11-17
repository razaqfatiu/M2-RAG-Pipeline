import type { AnnRetrievalMatch, ChunkRecord, RetrievalResult } from '../types.js';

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

const normalizeCosine = (score: number): number => {
  const bounded = Math.max(-1, Math.min(1, score));
  return (bounded + 1) / 2;
};

const normalizeAnnScore = (score: number): number => {
  if (!Number.isFinite(score)) {
    return 0;
  }
  return Math.max(0, Math.min(1, score));
};

export const cosineSimilarity = (a: number[], b: number[]): number => {
  if (a.length !== b.length) {
    throw new Error('Embedding dimensions do not match');
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const aVal = a[i] ?? 0;
    const bVal = b[i] ?? 0;
    dot += aVal * bVal;
    normA += aVal * aVal;
    normB += bVal * bVal;
  }
  if (!normA || !normB) {
    return 0;
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
};

interface DocInfo {
  id: string;
  text: string;
  startLine: number;
  endLine: number;
  source?: string;
}

interface RankChunksParams {
  queryEmbedding: number[];
  queryText: string;
  localChunks: ChunkRecord[];
  annMatches?: AnnRetrievalMatch[];
  topK: number;
  vectorWeight: number;
  annWeight: number;
}

export const rankChunks = ({
  queryEmbedding,
  queryText,
  localChunks,
  annMatches = [],
  topK,
  vectorWeight,
  annWeight,
}: RankChunksParams): RetrievalResult[] => {
  const docMap = new Map<string, DocInfo>();
  localChunks.forEach((chunk) => {
    const record: DocInfo = {
      id: chunk.id,
      text: chunk.text,
      startLine: chunk.startLine,
      endLine: chunk.endLine,
    };
    if (chunk.source) {
      record.source = chunk.source;
    }
    docMap.set(chunk.id, record);
  });

  annMatches.forEach((match) => {
    const text = (match.metadata?.text as string | undefined) ?? '';
    const startLine = Number(match.metadata?.startLine) || docMap.get(match.id)?.startLine || 0;
    const endLine = Number(match.metadata?.endLine) || docMap.get(match.id)?.endLine || 0;
    const source = (match.metadata?.source as string | undefined) ?? docMap.get(match.id)?.source;
    if (text) {
      const record: DocInfo = {
        id: match.id,
        text,
        startLine,
        endLine,
      };
      if (source) {
        record.source = source;
      }
      docMap.set(match.id, record);
    }
  });

  const queryTokens = tokenize(queryText);
  const queryTermFrequency = buildTermFrequency(queryTokens);

  const docs = Array.from(docMap.values());
  const preparedDocs = docs.map((doc) => {
    const tokens = tokenize(doc.text);
    return {
      doc,
      tokens,
      termFrequency: buildTermFrequency(tokens),
      uniqueTokens: new Set(tokens),
    };
  });

  const docFrequency = new Map<string, number>();
  preparedDocs.forEach(({ uniqueTokens }) => {
    uniqueTokens.forEach((token) => {
      docFrequency.set(token, (docFrequency.get(token) ?? 0) + 1);
    });
  });
  const totalDocs = preparedDocs.length || 1;

  const lexicalScores = new Map<string, number>();
  preparedDocs.forEach(({ doc, termFrequency, tokens }) => {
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
    lexicalScores.set(doc.id, score);
  });

  const maxLexicalScore = Math.max(...Array.from(lexicalScores.values()), 0);
  const lexicalNormalized = new Map<string, number>();
  lexicalScores.forEach((score, id) => {
    const normalized = maxLexicalScore ? score / maxLexicalScore : 0;
    lexicalNormalized.set(id, normalized);
  });

  const localVectorScores = new Map<string, number>();
  localChunks.forEach((chunk) => {
    const score = cosineSimilarity(queryEmbedding, chunk.embedding);
    localVectorScores.set(chunk.id, normalizeCosine(score));
  });

  const annVectorScores = new Map<string, number>();
  annMatches.forEach((match) => {
    annVectorScores.set(match.id, normalizeAnnScore(match.score));
  });

  const ids = Array.from(new Set([...lexicalNormalized.keys(), ...localVectorScores.keys(), ...annVectorScores.keys()]));
  const annContribution = annMatches.length ? annWeight : 0;
  const knnContribution = 1 - annContribution;

  const results: RetrievalResult[] = ids.map((id) => {
    const lexicalScore = lexicalNormalized.get(id) ?? 0;
    const knnScore = localVectorScores.get(id) ?? 0;
    const annScore = annVectorScores.get(id) ?? 0;
    const combinedVectorScore = knnContribution * knnScore + annContribution * annScore;
    const vectorComponent = vectorWeight * combinedVectorScore;
    const lexicalComponent = (1 - vectorWeight) * lexicalScore;
    const finalScore = vectorComponent + lexicalComponent;
    const doc = docMap.get(id);
    const result: RetrievalResult = {
      chunk_id: id,
      text: doc?.text ?? '',
      score: Number(finalScore.toFixed(4)),
      vector_score: Number(combinedVectorScore.toFixed(4)),
      knn_vector_score: Number(knnScore.toFixed(4)),
      ann_vector_score: Number(annScore.toFixed(4)),
      lexical_score: Number(lexicalScore.toFixed(4)),
      startLine: doc?.startLine ?? 0,
      endLine: doc?.endLine ?? 0,
    };
    if (doc?.source) {
      result.source = doc.source;
    }
    return result;
  });

  return results
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
};
