import OpenAI from 'openai';
import { openRouterConfig } from '../config.js';

let client: OpenAI | null = null;

export const getOpenRouterClient = (): OpenAI => {
  if (client) {
    return client;
  }

  if (!openRouterConfig.apiKey) {
    throw new Error('Missing OPENROUTER_API_KEY. Provide it in the environment or .env file.');
  }

  const defaultHeaders: Record<string, string> = {};
  if (openRouterConfig.appName) {
    defaultHeaders['X-Title'] = openRouterConfig.appName;
  }

  client = new OpenAI({
    apiKey: openRouterConfig.apiKey,
    baseURL: openRouterConfig.baseUrl,
    defaultHeaders,
  });

  return client;
};
