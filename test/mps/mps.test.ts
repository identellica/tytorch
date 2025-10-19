import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: mps()', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS mps() tests');
    }
  });

  describe('Moving from CPU to MPS', () => {
    it('should move tensor from CPU to MPS', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      expectDevice(a, 'cpu');

      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [1, 1, 1, 1]);
    });

    it('should move 1D tensor from CPU to MPS', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'cpu' });
      expectDevice(a, 'cpu');

      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [1, 2, 3, 4, 5]);
    });

    it('should move 3D tensor from CPU to MPS', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      expectDevice(a, 'cpu');

      const result = a.mps();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 3, 4]);
    });
  });

  describe('Already on MPS', () => {
    it('should handle tensor already on MPS', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [1, 1, 1, 1]);
    });

    it('should handle 1D tensor already on MPS', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [1, 2, 3]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values when moving from CPU to MPS', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'cpu' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [1.5, 2.5, 3.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([3, 3], { device: 'cpu' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0, 0, 0, 0]);
    });
  });

  describe('After CPU Operations', () => {
    it('should move result of CPU operations to MPS', () => {
      const a = torch.ones([2, 2], { device: 'cpu' }).mul(5);
      expectDevice(a, 'cpu');

      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5, 5]);
    });

    it('should move result of chained CPU operations to MPS', () => {
      const a = torch.ones([3], { device: 'cpu' }).mul(2).add(3);
      expectDevice(a, 'cpu');

      const result = a.mps();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain mps() with MPS operations', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.mps().add(10);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [11, 11, 11, 11]);
    });

    it('should handle conversion and operations', () => {
      const a = torch.ones([2], { device: 'cpu' });
      const result = a.mps().mul(2);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [2, 2]);
    });

    it('should chain mps() with cpu() for round-trip', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.mps().cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3]);
    });
  });

  describe('Different Dtypes', () => {
    it('should handle float32 tensors from CPU', () => {
      const a = torch.ones([2, 2], { device: 'cpu', dtype: 'float32' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expect(result.dtype).toBe('float32');
    });

    it('should handle int32 tensors from CPU', () => {
      const a = torch.ones([2, 2], { device: 'cpu', dtype: 'int32' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expect(result.dtype).toBe('int32');
    });

    it('should preserve float32 dtype on MPS', () => {
      const a = torch.ones([2, 2], { device: 'mps', dtype: 'float32' });
      const result = a.mps();

      expectDevice(result, 'mps');
      expect(result.dtype).toBe('float32');
    });
  });
});
