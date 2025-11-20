import path from 'node:path';
import dotenv from 'dotenv';

dotenv.config();

const rootDir = process.cwd();

const toNumber = (value: string | undefined, fallback: number): number => {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
};

const toWeight = (value: string | undefined, fallback: number): number => {
  if (value === undefined) {
    return fallback;
  }
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) {
    return fallback;
  }
  if (parsed < 0) {
    return 0;
  }
  if (parsed > 1) {
    return 1;
  }
  return parsed;
};

const parseProviders = (value: string | undefined): Array<'pinecone' | 'faiss'> => {
  if (!value) {
    return ['faiss', 'pinecone'];
  }
  const providers = value
    .split(',')
    .map((entry) => entry.trim().toLowerCase())
    .filter(Boolean);
  const allowed = providers.filter((provider): provider is 'pinecone' | 'faiss' => provider === 'pinecone' || provider === 'faiss');
  return allowed.length ? Array.from(new Set(allowed)) : ['faiss', 'pinecone'];
};

export const paths = {
  sourceDocument: path.join(rootDir, 'data/faq_document.txt'),
  indexFile: path.join(rootDir, 'data/index.json'),
  outputsDir: path.join(rootDir, 'outputs'),
};

export const chunkingConfig = {
  chunkSize: toNumber(process.env.CHUNK_SIZE, 450),
  chunkOverlap: toNumber(process.env.CHUNK_OVERLAP, 75),
  minChunks: 30,
};

export const retrievalConfig = {
  topK: toNumber(process.env.RAG_TOP_K, 5),
  vectorWeight: toWeight(process.env.RAG_VECTOR_WEIGHT, 0.65),
  annWeight: toWeight(process.env.RAG_ANN_WEIGHT, 0.5),
};

const toOptionalNumber = (value: string | undefined): number | undefined => {
  if (value === undefined) {
    return undefined;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
};

export const pineconeConfig = {
  apiKey: process.env.PINECONE_API_KEY ?? '',
  indexName: process.env.PINECONE_INDEX ?? '',
  namespace: process.env.PINECONE_NAMESPACE ?? 'andela-faq',
  cloud: process.env.PINECONE_CLOUD ?? 'aws',
  region: process.env.PINECONE_REGION ?? 'us-east-1',
  dimension: toOptionalNumber(process.env.PINECONE_DIMENSION),
};

export const vectorProviderConfig = {
  providers: parseProviders(process.env.VECTOR_PROVIDERS),
  faissIndexPath: process.env.FAISS_INDEX_PATH ?? path.join(rootDir, 'data/vectorstores/faiss'),
};

export const openRouterConfig = {
  apiKey: process.env.OPENROUTER_API_KEY ?? '',
  baseUrl: process.env.OPENROUTER_BASE_URL ?? 'https://openrouter.ai/api/v1',
  completionModel: process.env.OPENROUTER_COMPLETION_MODEL ?? 'openrouter/auto',
  embedModel: process.env.OPENROUTER_EMBED_MODEL ?? 'text-embedding-3-large',
  evaluatorModel: process.env.OPENROUTER_EVALUATOR_MODEL,
  siteUrl: process.env.OPENROUTER_SITE_URL,
  appName: process.env.OPENROUTER_APP_NAME,
};

export const runConfig = {
  chunking: chunkingConfig,
  retrieval: retrievalConfig,
  vectorProviders: vectorProviderConfig,
  pinecone: pineconeConfig,
  openRouter: openRouterConfig,
};
