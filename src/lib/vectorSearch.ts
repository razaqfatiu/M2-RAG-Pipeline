import type { AnnRetrievalMatch, ChunkMetadata, RetrievalResult } from '../types.js';

type Provider = 'faiss' | 'pinecone';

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

interface RankParams {
  question: string;
  chunks: ChunkMetadata[];
  matches: AnnRetrievalMatch[];
  vectorWeight: number;
  annWeight: number;
  topK: number;
}

const groupMatches = (matches: AnnRetrievalMatch[], provider: Provider) =>
  matches.filter((match) => match.provider === provider);

const toScoreMap = (matches: AnnRetrievalMatch[]) => {
  const map = new Map<string, number>();
  matches.forEach((match) => {
    if (!match.id) {
      return;
    }
    map.set(match.id, Math.max(map.get(match.id) ?? 0, match.score));
  });
  return map;
};

export const rankChunks = ({
  question,
  chunks,
  matches,
  vectorWeight,
  annWeight,
  topK,
}: RankParams): RetrievalResult[] => {
  const docMap = new Map<string, ChunkMetadata>();
  chunks.forEach((chunk) => {
    docMap.set(chunk.id, chunk);
  });

  const faissScores = toScoreMap(groupMatches(matches, 'faiss'));
  const pineconeScores = toScoreMap(groupMatches(matches, 'pinecone'));

  const queryTokens = tokenize(question);
  const queryTermFrequency = buildTermFrequency(queryTokens);

  const lexicalScores = new Map<string, number>();
  const docFrequency = new Map<string, number>();
  chunks.forEach((chunk) => {
    const tokens = tokenize(chunk.text);
    const uniqueTokens = new Set(tokens);
    uniqueTokens.forEach((token) => {
      docFrequency.set(token, (docFrequency.get(token) ?? 0) + 1);
    });
  });

  chunks.forEach((chunk) => {
    const tokens = tokenize(chunk.text);
    let score = 0;
    const tokenLength = tokens.length || 1;
    const termFrequency = buildTermFrequency(tokens);
    Object.entries(queryTermFrequency).forEach(([term, qFreq]) => {
      const chunkFreq = termFrequency[term];
      if (!chunkFreq) {
        return;
      }
      const docFreq = docFrequency.get(term) ?? 1;
      const idf = Math.log(1 + chunks.length / docFreq);
      const tf = chunkFreq / tokenLength;
      score += qFreq * tf * idf;
    });
    lexicalScores.set(chunk.id, score);
  });

  const maxLexical = Math.max(...Array.from(lexicalScores.values()), 0);
  const lexicalNormalized = new Map<string, number>();
  lexicalScores.forEach((score, id) => {
    lexicalNormalized.set(id, maxLexical ? score / maxLexical : 0);
  });

  const vectorProviders: Provider[] = [];
  if (faissScores.size) {
    vectorProviders.push('faiss');
  }
  if (pineconeScores.size) {
    vectorProviders.push('pinecone');
  }

  let annContribution = vectorProviders.includes('pinecone') ? annWeight : 0;
  if (!vectorProviders.includes('faiss')) {
    annContribution = vectorProviders.length ? 1 : 0;
  }
  let knnContribution = vectorProviders.includes('faiss') ? 1 - annContribution : 0;
  if (!vectorProviders.includes('pinecone')) {
    knnContribution = vectorProviders.length ? 1 : 0;
  }

  const ids = new Set<string>(chunks.map((chunk) => chunk.id));
  const hasVectorMatches = vectorProviders.length > 0;
  const effectiveVectorWeight = hasVectorMatches ? vectorWeight : 0;
  const lexicalWeight = hasVectorMatches ? 1 - vectorWeight : 1;

  const results: RetrievalResult[] = [];
  ids.forEach((id) => {
    const chunk = docMap.get(id);
    if (!chunk) {
      return;
    }
    const lexicalScore = lexicalNormalized.get(id) ?? 0;
    const faissScore = faissScores.get(id) ?? 0;
    const pineconeScore = pineconeScores.get(id) ?? 0;
    const vectorComponent = effectiveVectorWeight
      ? effectiveVectorWeight * (knnContribution * faissScore + annContribution * pineconeScore)
      : 0;
    const lexicalComponent = lexicalWeight * lexicalScore;
    const finalScore = vectorComponent + lexicalComponent;
    const providerBreakdown: NonNullable<RetrievalResult['provider_breakdown']> = {};
    if (faissScores.has(id)) {
      providerBreakdown.faiss = Number(faissScore.toFixed(4));
    }
    if (pineconeScores.has(id)) {
      providerBreakdown.pinecone = Number(pineconeScore.toFixed(4));
    }
    if (lexicalScore) {
      providerBreakdown.lexical = Number(lexicalScore.toFixed(4));
    }

    const result: RetrievalResult = {
      chunk_id: id,
      text: chunk.text,
      score: Number(finalScore.toFixed(4)),
      vector_score: Number((knnContribution * faissScore + annContribution * pineconeScore).toFixed(4)),
      knn_vector_score: Number(faissScore.toFixed(4)),
      ann_vector_score: Number(pineconeScore.toFixed(4)),
      lexical_score: Number(lexicalScore.toFixed(4)),
      startLine: chunk.startLine,
      endLine: chunk.endLine,
      source: chunk.source,
    };

    if (Object.keys(providerBreakdown).length) {
      result.provider_breakdown = providerBreakdown;
    }

    results.push(result);
  });

  return results
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
};
