import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: unsqueeze', () => {
  describe('Basic Unsqueezing', () => {
    it('should unsqueeze 1D tensor at position 0', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 4]);
      expect(result.toArray()).toEqual([1, 2, 3, 4]);
    });

    it('should unsqueeze 1D tensor at position 1', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.unsqueeze(1);

      expect(result.shape).toEqual([4, 1]);
      expect(result.toArray()).toEqual([1, 2, 3, 4]);
    });

    it('should unsqueeze 2D tensor at position 0', () => {
      const a = torch.ones([2, 3]);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 2, 3]);
    });

    it('should unsqueeze 2D tensor at position 1', () => {
      const a = torch.ones([2, 3]);
      const result = a.unsqueeze(1);

      expect(result.shape).toEqual([2, 1, 3]);
    });

    it('should unsqueeze 2D tensor at position 2', () => {
      const a = torch.ones([2, 3]);
      const result = a.unsqueeze(2);

      expect(result.shape).toEqual([2, 3, 1]);
    });

    it('should unsqueeze 3D tensor at position 0', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 2, 3, 4]);
    });
  });

  describe('Negative Indexing', () => {
    it('should unsqueeze with negative index -1 (last position)', () => {
      const a = torch.tensor([1, 2, 3]);
      const result = a.unsqueeze(-1);

      expect(result.shape).toEqual([3, 1]);
    });

    it('should unsqueeze with negative index -2', () => {
      const a = torch.tensor([1, 2, 3]);
      const result = a.unsqueeze(-2);

      expect(result.shape).toEqual([1, 3]);
    });

    it('should unsqueeze 2D tensor with negative index', () => {
      const a = torch.ones([2, 3]);
      const result = a.unsqueeze(-1);

      expect(result.shape).toEqual([2, 3, 1]);
    });

    it('should unsqueeze 2D tensor with negative index -3', () => {
      const a = torch.ones([2, 3]);
      const result = a.unsqueeze(-3);

      expect(result.shape).toEqual([1, 2, 3]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after unsqueezing', () => {
      const a = torch.tensor([10, 20, 30, 40]);
      const result = a.unsqueeze(0);

      expect(result.toArray()).toEqual([10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]);
      const result = a.unsqueeze(1);

      expect(result.toArray()).toEqual([-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]);
      const result = a.unsqueeze(0);

      expect(result.toArray()).toEqual([1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6]);
      const result = a.unsqueeze(0);

      expect(result.toArray()).toEqual([0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Common Use Cases', () => {
    it('should add batch dimension to single sample', () => {
      // Common: convert single sample [features] to batch [1, features]
      const sample = torch.tensor([1, 2, 3, 4, 5]);
      const batched = sample.unsqueeze(0);

      expect(batched.shape).toEqual([1, 5]);
    });

    it('should add channel dimension to grayscale image', () => {
      // Common: convert [H, W] to [1, H, W] or [H, W, 1]
      const image = torch.ones([28, 28]);
      const withChannel = image.unsqueeze(0);

      expect(withChannel.shape).toEqual([1, 28, 28]);
    });

    it('should convert row vector to column vector', () => {
      const row = torch.tensor([1, 2, 3, 4]);
      const column = row.unsqueeze(1);

      expect(column.shape).toEqual([4, 1]);
    });

    it('should prepare tensor for broadcasting', () => {
      // Common: [3] -> [3, 1] for broadcasting with [3, 5]
      const a = torch.tensor([1, 2, 3]);
      const prepared = a.unsqueeze(1);

      expect(prepared.shape).toEqual([3, 1]);
    });
  });

  describe('Chaining', () => {
    it('should chain unsqueeze with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.unsqueeze(0).mul(2);

      expect(result.shape).toEqual([1, 4]);
      expect(result.toArray()).toEqual([2, 4, 6, 8]);
    });

    it('should chain multiple unsqueezes', () => {
      const a = torch.tensor([1, 2, 3]);
      const result = a.unsqueeze(0).unsqueeze(0);

      expect(result.shape).toEqual([1, 1, 3]);
    });

    it('should chain unsqueeze with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]);
      const result = a.reshape([2, 3]).unsqueeze(0);

      expect(result.shape).toEqual([1, 2, 3]);
    });

    it('should chain operations before unsqueeze', () => {
      const a = torch.ones([4]).mul(5);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 4]);
      expect(result.toArray()).toEqual([5, 5, 5, 5]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42]);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 1]);
      expect(result.toArray()).toEqual([42]);
    });

    it('should handle multiple unsqueezes at different positions', () => {
      const a = torch.tensor([1, 2, 3]);
      const b = a.unsqueeze(0); // [1, 3]
      const c = b.unsqueeze(2); // [1, 3, 1]

      expect(c.shape).toEqual([1, 3, 1]);
    });

    it('should work with large tensors', () => {
      const a = torch.ones([100]);
      const result = a.unsqueeze(0);

      expect(result.shape).toEqual([1, 100]);
    });
  });
});
