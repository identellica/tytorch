import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: transpose', () => {
  describe('Basic Transposition', () => {
    it('should transpose 2D tensor on CPU (swap rows and columns)', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' }).reshape([2, 3]);
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 2]);
      expectTensorValues(result, [1, 4, 2, 5, 3, 6]);
    });

    it('should transpose 3D tensor swapping first two dimensions', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 2, 4]);
    });

    it('should transpose 3D tensor swapping last two dimensions', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(1, 2);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 4, 3]);
    });

    it('should transpose 3D tensor swapping first and last dimensions', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(0, 2);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([4, 3, 2]);
    });

    it('should transpose 4D tensor', () => {
      const a = torch.ones([2, 3, 4, 5], { device: 'cpu' });
      const result = a.transpose(1, 3);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 5, 4, 3]);
    });
  });

  describe('Negative Indexing', () => {
    it('should transpose with negative indices', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(-1, -2);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 4, 3]);
    });

    it('should transpose mixing positive and negative indices', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(0, -1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([4, 3, 2]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after transposing 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' }).reshape([2, 2]);
      const result = a.transpose(0, 1);

      expectTensorValues(result, [1, 3, 2, 4]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' }).reshape([2, 2]);
      const result = a.transpose(0, 1);

      expectTensorValues(result, [-1, -3, -2, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'cpu' }).reshape([2, 2]);
      const result = a.transpose(0, 1);

      expectTensorValues(result, [1.5, 3.5, 2.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([2, 3], { device: 'cpu' });
      const result = a.transpose(0, 1);

      expectTensorValues(result, [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Symmetry and Identity', () => {
    it('should be its own inverse (double transpose)', () => {
      const original = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' }).reshape([2, 3]);
      const transposed = original.transpose(0, 1);
      const result = transposed.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual(original.shape);
      expectTensorValues(result, [1, 2, 3, 4, 5, 6]);
    });

    it('should handle transposing same dimension (no-op)', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.transpose(1, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3, 4]);
    });
  });

  describe('Common Use Cases', () => {
    it('should transpose matrix for linear algebra', () => {
      const matrix = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' }).reshape([2, 3]);
      const transposed = matrix.transpose(0, 1);

      expectDevice(transposed, 'cpu');
      expect(transposed.shape).toEqual([3, 2]);
    });

    it('should prepare batch for different layout', () => {
      const batch = torch.ones([32, 10, 512], { device: 'cpu' });
      const transposed = batch.transpose(0, 1);

      expectDevice(transposed, 'cpu');
      expect(transposed.shape).toEqual([10, 32, 512]);
    });
  });

  describe('After CPU Operations', () => {
    it('should transpose after CPU arithmetic', () => {
      const a = torch.ones([2, 3], { device: 'cpu' }).mul(5);
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 2]);
      expectTensorValues(result, [5, 5, 5, 5, 5, 5]);
    });

    it('should transpose after chained operations', () => {
      const a = torch.ones([2, 3], { device: 'cpu' }).mul(2).add(3);
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain transpose with CPU operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' }).reshape([2, 2]);
      const result = a.transpose(0, 1).mul(2);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [2, 6, 4, 8]);
    });

    it('should chain multiple transposes', () => {
      const a = torch.ones([2, 3, 4, 5], { device: 'cpu' });
      const result = a.transpose(0, 1).transpose(2, 3);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 2, 5, 4]);
    });

    it('should chain transpose with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' }).reshape([2, 3]);
      const result = a.transpose(0, 1).reshape([6]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([6]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle large tensors', () => {
      const a = torch.ones([100, 50], { device: 'cpu' });
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([50, 100]);
    });

    it('should handle non-square matrices', () => {
      const a = torch.ones([3, 7], { device: 'cpu' });
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([7, 3]);
    });

    it('should work with tensors with dimension size 1', () => {
      const a = torch.ones([1, 5], { device: 'cpu' });
      const result = a.transpose(0, 1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([5, 1]);
    });
  });
});
