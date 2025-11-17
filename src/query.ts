import { loadKnowledgeBase } from './lib/storage.js';
import { embedSingleText } from './lib/embedder.js';
import { rankChunks } from './lib/vectorSearch.js';
import { generateAnswer } from './lib/generator.js';
import { evaluateAnswer } from './lib/evaluator.js';
import { paths, retrievalConfig } from './config.js';
import type { RagResponse } from './types.js';

interface CliOptions {
  question: string;
  topK: number;
  evaluate: boolean;
}

const parseArgs = (): CliOptions => {
  const args = process.argv.slice(2);
  const textParts: string[] = [];
  let topK = retrievalConfig.topK;
  let evaluate = false;

  args.forEach((arg) => {
    if (arg.startsWith('--top-k=')) {
      const parsed = Number(arg.split('=')[1]);
      if (Number.isFinite(parsed) && parsed > 0) {
        topK = Math.floor(parsed);
      }
      return;
    }
    if (arg === '--evaluate') {
      evaluate = true;
      return;
    }
    if (!arg.startsWith('--')) {
      textParts.push(arg);
      return;
    }
    throw new Error(`Unknown argument: ${arg}`);
  });

  const question = textParts.join(' ').trim();
  if (!question) {
    throw new Error('Provide a user question. Example: npm run query "What is the uptime commitment?"');
  }

  return { question, topK, evaluate };
};

const main = async (): Promise<void> => {
  const options = parseArgs();
  const knowledgeBase = await loadKnowledgeBase(paths.indexFile);
  if (!knowledgeBase) {
    throw new Error('No index found. Run npm run build:index first.');
  }

  const queryEmbedding = await embedSingleText(options.question);
  const matches = rankChunks({
    queryEmbedding,
    queryText: options.question,
    chunks: knowledgeBase.chunks,
    topK: options.topK,
    vectorWeight: retrievalConfig.vectorWeight,
  });
  if (!matches.length) {
    throw new Error('Vector search returned no candidates.');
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

main().catch((error) => {
  console.error('Failed to answer question:', error);
  process.exitCode = 1;
});
