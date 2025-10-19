import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: flatten', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS flatten tests');
    }
  });

  describe('Basic Flattening', () => {
    it('should flatten 1D tensor (no-op) on MPS', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6]);
      expectTensorValues(result.cpu(), [1, 2, 3, 4, 5, 6]);
    });

    it('should flatten 2D tensor to 1D', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6]);
      expectTensorValues(result.cpu(), [1, 1, 1, 1, 1, 1]);
    });

    it('should flatten 3D tensor to 1D', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([24]);
    });

    it('should flatten 4D tensor to 1D', () => {
      const a = torch.ones([2, 2, 2, 2], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([16]);
    });
  });

  describe('Partial Flattening', () => {
    it('should flatten from dimension 1 onwards', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.flatten(1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 12]);
    });

    it('should flatten from dimension 0 to 1', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.flatten(0, 1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6, 4]);
    });

    it('should flatten from dimension 1 to 2', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.flatten(1, 2);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 12]);
    });

    it('should flatten middle dimensions', () => {
      const a = torch.ones([2, 3, 4, 5], { device: 'mps' });
      const result = a.flatten(1, 2);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 12, 5]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after flattening', () => {
      const a = torch.tensor([10, 20, 30, 40, 50, 60], { device: 'mps' });
      const b = a.reshape([2, 3]);
      const result = b.flatten();

      expectTensorValues(result.cpu(), [10, 20, 30, 40, 50, 60]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' });
      const b = a.reshape([2, 2]);
      const result = b.flatten();

      expectTensorValues(result.cpu(), [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' });
      const b = a.reshape([2, 2]);
      const result = b.flatten();

      expectTensorValues(result.cpu(), [1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6], { device: 'mps' });
      const b = a.reshape([2, 3]);
      const result = b.flatten();

      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0]);
    });

    it('should preserve order when partially flattening', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], { device: 'mps' });
      const b = a.reshape([2, 2, 3]);
      const result = b.flatten(1);

      expect(result.shape).toEqual([2, 6]);
      expectTensorValues(result.cpu(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    });
  });

  describe('After MPS Operations', () => {
    it('should flatten after MPS arithmetic', () => {
      const a = torch.ones([2, 3], { device: 'mps' }).mul(5);
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6]);
      expectTensorValues(result.cpu(), [5, 5, 5, 5, 5, 5]);
    });

    it('should flatten after chained operations', () => {
      const a = torch.ones([2, 3], { device: 'mps' }).mul(2).add(3);
      const result = a.flatten();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain flatten with MPS operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.reshape([2, 2]).flatten().mul(2);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [2, 4, 6, 8]);
    });

    it('should chain flatten with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'mps' });
      const result = a.reshape([2, 2, 2]).flatten().reshape([4, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 2]);
    });

    it('should chain flatten with device transfer', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.mps().reshape([2, 2]).flatten().cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3, 4]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([10, 10], { device: 'mps' });
      const result = a.flatten();

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([100]);
    });
  });
});
