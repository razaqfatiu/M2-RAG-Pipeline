import { pathToFileURL } from 'node:url';
import { createEmbeddingsClient } from './lib/langchainClient.js';
import { loadKnowledgeBase } from './lib/storage.js';
import { rankChunks } from './lib/vectorSearch.js';
import { generateAnswer } from './lib/generator.js';
import { evaluateAnswer } from './lib/evaluator.js';
import { paths, retrievalConfig } from './config.js';
import type { RagResponse } from './types.js';
import { queryVectorProviders } from './lib/vectorProviders.js';

interface CliOptions {
  question: string;
  topK: number;
  evaluate: boolean;
}

const normalizeArg = (raw: string | undefined): string => {
  if (!raw) {
    return '';
  }
  const trimmed = raw.trim();
  if (trimmed.startsWith('[') && trimmed.endsWith(']') && trimmed.length > 2) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
};

export const parseCliArgs = (args: string[]): CliOptions => {
  const textParts: string[] = [];
  let topK = retrievalConfig.topK;
  let evaluate = false;

  for (let i = 0; i < args.length; i += 1) {
    const originalRaw = args[i];
    if (originalRaw === undefined) {
      continue;
    }
    const arg = normalizeArg(originalRaw);

    if (arg.startsWith('--top-k=')) {
      const parsed = Number(arg.split('=')[1]);
      if (Number.isFinite(parsed) && parsed > 0) {
        topK = Math.floor(parsed);
      }
      continue;
    }

    if (arg === '--top-k') {
      const next = args[i + 1];
      if (next) {
        const normalized = normalizeArg(next);
        const parsed = Number(normalized);
        if (Number.isFinite(parsed) && parsed > 0) {
          topK = Math.floor(parsed);
          i += 1;
          continue;
        }
      }
      throw new Error('Expected a numeric value after --top-k');
    }

    if (arg.startsWith('--evaluate=')) {
      const value = arg.split('=')[1]?.toLowerCase();
      evaluate = value !== 'false' && value !== '0';
      continue;
    }

    if (arg === '--evaluate') {
      const next = args[i + 1];
      if (next && !normalizeArg(next).startsWith('--')) {
        const normalized = normalizeArg(next).toLowerCase();
        evaluate = normalized !== 'false' && normalized !== '0';
        i += 1;
      } else {
        evaluate = true;
      }
      continue;
    }

    if (arg.startsWith('--question=')) {
      const questionValue = arg.slice('--question='.length);
      if (questionValue) {
        textParts.push(questionValue);
      }
      continue;
    }

    if (arg === '--question') {
      const next = args[i + 1];
      if (next) {
        textParts.push(next);
        i += 1;
        continue;
      }
      throw new Error('Expected text after --question');
    }

    if (arg.startsWith('--')) {
      throw new Error(`Unknown argument: ${originalRaw}`);
    }

    textParts.push(originalRaw);
  }

  const question = textParts.join(' ').trim();
  if (!question) {
    throw new Error('Provide a user question. Example: npm run query "What is the uptime commitment?"');
  }

  return { question, topK, evaluate };
};

const parseArgs = (): CliOptions => parseCliArgs(process.argv.slice(2));

const main = async (): Promise<void> => {
  const options = parseArgs();
  const knowledgeBase = await loadKnowledgeBase(paths.indexFile);
  if (!knowledgeBase) {
    throw new Error('No index found. Run npm run build:index first.');
  }

  const embeddings = createEmbeddingsClient();
  const vectorMatches = await queryVectorProviders(options.question, options.topK, embeddings);

  const matches = rankChunks({
    question: options.question,
    chunks: knowledgeBase.chunks,
    matches: vectorMatches,
    vectorWeight: retrievalConfig.vectorWeight,
    annWeight: retrievalConfig.annWeight,
    topK: options.topK,
  });

  if (!matches.length) {
    throw new Error('Retrieval returned no candidates.');
  }

  const answer = await generateAnswer(options.question, matches);
  let score: number | null = null;

  if (options.evaluate) {
    score = await evaluateAnswer(options.question, answer, matches);
  }

  const response: RagResponse = {
    user_question: options.question,
    system_answer: answer,
    chunks_related: matches,
    quality_score: score,
  };

  console.log(JSON.stringify(response, null, 2));
};

const isCliEntry = () => {
  try {
    return pathToFileURL(process.argv[1] ?? '').href === import.meta.url;
  } catch {
    return false;
  }
};

if (isCliEntry()) {
  main().catch((error) => {
    console.error('Failed to answer question:', error);
    process.exitCode = 1;
  });
}
