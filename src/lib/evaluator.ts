import { openRouterConfig } from '../config.js';
import { getOpenRouterClient } from '../services/openrouterClient.js';
import type { RetrievalResult } from '../types.js';

const SCORE_REGEX = /([0-9]+(?:\.[0-9]+)?)/;

export const evaluateAnswer = async (
  question: string,
  answer: string,
  context: RetrievalResult[],
): Promise<number | null> => {
  const model = openRouterConfig.evaluatorModel ?? openRouterConfig.completionModel;
  if (!model) {
    return null;
  }

  const client = getOpenRouterClient();
  const contextSummary = context
    .map((chunk) => `Chunk ${chunk.chunk_id}: ${chunk.text}`)
    .join('\n\n');

  const messages = [
    {
      role: 'system' as const,
      content:
        'You are a strict evaluator scoring assistant answers on a 0-10 scale. Score based on relevance, accuracy, and completeness using the provided context. Return ONLY the numeric score.',
    },
    {
      role: 'user' as const,
      content: `Question: ${question}\nAnswer: ${answer}\nContext: ${contextSummary}\n\nScore (0-10):`,
    },
  ];

  const completion = await client.chat.completions.create({
    model,
    temperature: 0,
    messages,
  });

  const content = completion.choices[0]?.message?.content ?? '';
  const match = content.match(SCORE_REGEX);
  if (!match) {
    return null;
  }
  const score = Number(match[1]);
  if (!Number.isFinite(score)) {
    return null;
  }
  return Math.min(10, Math.max(0, score));
};
