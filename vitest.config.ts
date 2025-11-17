import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.ts', '**/*.{test,spec}.ts'],
    environment: 'node',
  },
});
