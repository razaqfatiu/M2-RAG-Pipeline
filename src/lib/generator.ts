import { openRouterConfig } from '../config.js';
import { getOpenRouterClient } from '../services/openrouterClient.js';
import type { RetrievalResult } from '../types.js';

export const generateAnswer = async (
  question: string,
  context: RetrievalResult[],
): Promise<string> => {
  const client = getOpenRouterClient();
  const contextString = context
    .map((chunk) => `Chunk ${chunk.chunk_id} (lines ${chunk.startLine}-${chunk.endLine}):\n${chunk.text}`)
    .join('\n\n');

  const messages = [
    {
      role: 'system' as const,
      content:
        'You are the Andela Nexus FAQ assistant. Answer using only the provided context. Cite chunk ids in brackets (e.g., [chunk-4]). If no answer exists, say you cannot find the information.',
    },
    {
      role: 'user' as const,
      content: `Context:\n${contextString}\n\nQuestion: ${question}\nProvide a concise answer using bullet points if appropriate.`,
    },
  ];

  const completion = await client.chat.completions.create({
    model: openRouterConfig.completionModel,
    temperature: 0.2,
    messages,
  });

  const answer = completion.choices[0]?.message?.content?.trim();
  if (!answer) {
    throw new Error('LLM returned an empty response');
  }
  return answer;
};
