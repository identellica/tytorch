import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: cpu()', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS cpu() tests');
    }
  });

  describe('Moving from MPS to CPU', () => {
    it('should move tensor from MPS to CPU', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      expectDevice(a, 'mps');

      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 1, 1, 1]);
    });

    it('should move 1D tensor from MPS to CPU', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'mps' });
      expectDevice(a, 'mps');

      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3, 4, 5]);
    });

    it('should move 3D tensor from MPS to CPU', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      expectDevice(a, 'mps');

      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3, 4]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values when moving from MPS to CPU', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'mps' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5], { device: 'mps' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1.5, 2.5, 3.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([3, 3], { device: 'mps' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [0, 0, 0, 0, 0, 0, 0, 0, 0]);
    });
  });

  describe('After MPS Operations', () => {
    it('should move result of MPS operations to CPU', () => {
      const a = torch.ones([2, 2], { device: 'mps' }).mul(5);
      expectDevice(a, 'mps');

      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5, 5]);
    });

    it('should move result of chained MPS operations to CPU', () => {
      const a = torch.ones([3], { device: 'mps' }).mul(2).add(3);
      expectDevice(a, 'mps');

      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain cpu() with CPU operations', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const result = a.cpu().add(10);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [11, 11, 11, 11]);
    });

    it('should handle multiple conversions', () => {
      const a = torch.ones([2], { device: 'mps' });
      const result = a.cpu().mul(2);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [2, 2]);
    });
  });

  describe('Different Dtypes', () => {
    it('should handle float32 tensors from MPS', () => {
      const a = torch.ones([2, 2], { device: 'mps', dtype: 'float32' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.dtype).toBe('float32');
    });

    it('should handle int32 tensors from MPS', () => {
      const a = torch.ones([2, 2], { device: 'mps', dtype: 'int32' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.dtype).toBe('int32');
    });
  });
});
