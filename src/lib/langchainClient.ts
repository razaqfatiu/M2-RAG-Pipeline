import { OpenAIEmbeddings } from '@langchain/openai';
import { openRouterConfig } from '../config.js';

const defaultHeaders: Record<string, string> = {};
if (openRouterConfig.siteUrl) {
  defaultHeaders['HTTP-Referer'] = openRouterConfig.siteUrl;
}
if (openRouterConfig.appName) {
  defaultHeaders['X-Title'] = openRouterConfig.appName;
}

export const createEmbeddingsClient = (): OpenAIEmbeddings => {
  if (!openRouterConfig.apiKey) {
    throw new Error('Missing OPENROUTER_API_KEY.');
  }
  return new OpenAIEmbeddings({
    apiKey: openRouterConfig.apiKey,
    model: openRouterConfig.embedModel,
    configuration: {
      baseURL: openRouterConfig.baseUrl,
      defaultHeaders,
    },
  });
};
