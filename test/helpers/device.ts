import { beforeAll } from 'vitest';
import { torch } from '../../src/index.js';

/**
 * Check if MPS is available
 */
export function isMpsAvailable(): boolean {
  try {
    const t = torch.ones([2, 2]).mps();
    return t.device === 'mps';
  } catch (e) {
    return false;
  }
}

/**
 * Check if CUDA is available
 */
export function isCudaAvailable(): boolean {
  try {
    const t = torch.ones([2, 2]).cuda();
    return t.device.startsWith('cuda');
  } catch (e) {
    return false;
  }
}

/**
 * Skip all tests in this suite if MPS is not available
 * Usage: Call this at the top level of a describe block
 */
export function skipIfMpsNotAvailable() {
  beforeAll(() => {
    if (!isMpsAvailable()) {
      // This will skip the entire suite
      throw new Error('MPS is not available - skipping MPS tests');
    }
  });
}

/**
 * Skip all tests in this suite if CUDA is not available
 * Usage: Call this at the top level of a describe block
 */
export function skipIfCudaNotAvailable() {
  beforeAll(() => {
    if (!isCudaAvailable()) {
      throw new Error('CUDA is not available - skipping CUDA tests');
    }
  });
}
