import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // Use threads but allow native addons
    pool: 'threads',
    poolOptions: {
      threads: {
        singleThread: true,
      },
    },
    // Test files pattern
    include: ['test/**/*.{test,spec}.{js,mjs,cjs,ts,mts,cts,jsx,tsx}'],
    // Global test timeout
    testTimeout: 10000,
    // Show test output
    reporters: ['verbose'],
  },
});
