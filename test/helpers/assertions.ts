import { expect } from 'vitest';
import type { Tensor } from '../../src/index.js';

/**
 * Assert that two arrays are approximately equal (for floating point comparisons)
 */
export function expectArraysClose(actual: number[], expected: number[], tolerance = 1e-5) {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    expect(Math.abs(actual[i] - expected[i])).toBeLessThan(tolerance);
  }
}

/**
 * Assert tensor values match expected array
 */
export function expectTensorValues(tensor: Tensor, expected: number[], tolerance = 1e-5) {
  const actual = tensor.toArray();
  expectArraysClose(actual, expected, tolerance);
}

/**
 * Assert tensor is on the specified device
 */
export function expectDevice(tensor: Tensor, device: string) {
  expect(tensor.device).toBe(device);
}

/**
 * Assert tensor has the specified dtype
 */
export function expectDtype(tensor: Tensor, dtype: string) {
  expect(tensor.dtype).toBe(dtype);
}

/**
 * Assert tensor has the specified shape
 */
export function expectShape(tensor: Tensor, shape: number[]) {
  expect(tensor.shape).toEqual(shape);
}
