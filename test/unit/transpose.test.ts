import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: transpose', () => {
  describe('Basic Transposition', () => {
    it('should transpose 2D tensor (swap rows and columns)', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([3, 2]);
      expect(result.toArray()).toEqual([1, 4, 2, 5, 3, 6]);
    });

    it('should transpose 3D tensor swapping first two dimensions', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([3, 2, 4]);
    });

    it('should transpose 3D tensor swapping last two dimensions', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(1, 2);

      expect(result.shape).toEqual([2, 4, 3]);
    });

    it('should transpose 3D tensor swapping first and last dimensions', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(0, 2);

      expect(result.shape).toEqual([4, 3, 2]);
    });

    it('should transpose 4D tensor', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.transpose(1, 3);

      expect(result.shape).toEqual([2, 5, 4, 3]);
    });
  });

  describe('Negative Indexing', () => {
    it('should transpose with negative indices', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(-1, -2);

      expect(result.shape).toEqual([2, 4, 3]);
    });

    it('should transpose mixing positive and negative indices', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(0, -1);

      expect(result.shape).toEqual([4, 3, 2]);
    });

    it('should transpose with -1 and -2', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const result = a.transpose(-2, -1);

      expect(result.shape).toEqual([3, 2]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after transposing 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4]).reshape([2, 2]);
      const result = a.transpose(0, 1);

      // [[1, 2], [3, 4]] -> [[1, 3], [2, 4]]
      expect(result.toArray()).toEqual([1, 3, 2, 4]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]).reshape([2, 2]);
      const result = a.transpose(0, 1);

      expect(result.toArray()).toEqual([-1, -3, -2, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]).reshape([2, 2]);
      const result = a.transpose(0, 1);

      expect(result.toArray()).toEqual([1.5, 3.5, 2.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([2, 3]);
      const result = a.transpose(0, 1);

      expect(result.toArray()).toEqual([0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Symmetry and Identity', () => {
    it('should be its own inverse (double transpose)', () => {
      const original = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const transposed = original.transpose(0, 1);
      const result = transposed.transpose(0, 1);

      expect(result.shape).toEqual(original.shape);
      expect(result.toArray()).toEqual(original.toArray());
    });

    it('should handle transposing same dimension (no-op)', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.transpose(1, 1);

      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should handle order of dimensions (commutative)', () => {
      const a = torch.ones([2, 3, 4]);
      const result1 = a.transpose(0, 2);
      const result2 = a.transpose(2, 0);

      expect(result1.shape).toEqual(result2.shape);
    });
  });

  describe('Common Use Cases', () => {
    it('should transpose matrix for linear algebra', () => {
      // Common: A^T for matrix operations
      const matrix = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const transposed = matrix.transpose(0, 1);

      expect(transposed.shape).toEqual([3, 2]);
    });

    it('should convert from CHW to HWC format', () => {
      // Common: Convert image from [Channels, Height, Width] to [Height, Width, Channels]
      const chw = torch.ones([3, 28, 28]); // [C, H, W]
      const hwc = chw.transpose(0, 2).transpose(0, 1); // Swap to [H, W, C]

      expect(hwc.shape).toEqual([28, 28, 3]);
    });

    it('should prepare batch for different layout', () => {
      // Common: Rearrange batch dimensions for certain operations
      const batch = torch.ones([32, 10, 512]); // [batch, seq, features]
      const transposed = batch.transpose(0, 1); // [seq, batch, features]

      expect(transposed.shape).toEqual([10, 32, 512]);
    });
  });

  describe('Chaining', () => {
    it('should chain transpose with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4]).reshape([2, 2]);
      const result = a.transpose(0, 1).mul(2);

      expect(result.shape).toEqual([2, 2]);
      expect(result.toArray()).toEqual([2, 6, 4, 8]);
    });

    it('should chain multiple transposes', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.transpose(0, 1).transpose(2, 3);

      expect(result.shape).toEqual([3, 2, 5, 4]);
    });

    it('should chain transpose with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const result = a.transpose(0, 1).reshape([6]);

      expect(result.shape).toEqual([6]);
    });

    it('should chain operations before transpose', () => {
      const a = torch.ones([2, 3]).mul(5);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([3, 2]);
      expect(result.toArray()).toEqual([5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle 1D tensor (treated as 2D with unsqueeze)', () => {
      const a = torch.tensor([1, 2, 3]).unsqueeze(0);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([3, 1]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([100, 50]);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([50, 100]);
    });

    it('should handle non-square matrices', () => {
      const a = torch.ones([3, 7]);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([7, 3]);
    });

    it('should work with tensors with dimension size 1', () => {
      const a = torch.ones([1, 5]);
      const result = a.transpose(0, 1);

      expect(result.shape).toEqual([5, 1]);
    });
  });
});
