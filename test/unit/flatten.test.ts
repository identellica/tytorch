import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: flatten', () => {
  describe('Basic Flattening', () => {
    it('should flatten 1D tensor (no-op)', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]);
      const result = a.flatten();

      expect(result.shape).toEqual([6]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6]);
    });

    it('should flatten 2D tensor to 1D', () => {
      const a = torch.ones([2, 3]);
      const result = a.flatten();

      expect(result.shape).toEqual([6]);
      expect(result.toArray()).toEqual([1, 1, 1, 1, 1, 1]);
    });

    it('should flatten 3D tensor to 1D', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.flatten();

      expect(result.shape).toEqual([24]);
      expect(result.toArray().length).toBe(24);
    });

    it('should flatten 4D tensor to 1D', () => {
      const a = torch.ones([2, 2, 2, 2]);
      const result = a.flatten();

      expect(result.shape).toEqual([16]);
      expect(result.toArray().length).toBe(16);
    });
  });

  describe('Partial Flattening', () => {
    it('should flatten from dimension 1 onwards', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.flatten(1);

      expect(result.shape).toEqual([2, 12]);
    });

    it('should flatten from dimension 0 to 1', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.flatten(0, 1);

      expect(result.shape).toEqual([6, 4]);
    });

    it('should flatten from dimension 1 to 2', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.flatten(1, 2);

      expect(result.shape).toEqual([2, 12]);
    });

    it('should flatten middle dimensions', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.flatten(1, 2);

      expect(result.shape).toEqual([2, 12, 5]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after flattening', () => {
      const a = torch.tensor([10, 20, 30, 40, 50, 60]);
      const b = a.reshape([2, 3]);
      const result = b.flatten();

      expect(result.toArray()).toEqual([10, 20, 30, 40, 50, 60]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]);
      const b = a.reshape([2, 2]);
      const result = b.flatten();

      expect(result.toArray()).toEqual([-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]);
      const b = a.reshape([2, 2]);
      const result = b.flatten();

      expect(result.toArray()).toEqual([1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6]);
      const b = a.reshape([2, 3]);
      const result = b.flatten();

      expect(result.toArray()).toEqual([0, 0, 0, 0, 0, 0]);
    });

    it('should preserve order when partially flattening', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
      const b = a.reshape([2, 2, 3]);
      const result = b.flatten(1);

      expect(result.shape).toEqual([2, 6]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    });
  });

  describe('Chaining', () => {
    it('should chain flatten with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.reshape([2, 2]).flatten().mul(2);

      expect(result.shape).toEqual([4]);
      expect(result.toArray()).toEqual([2, 4, 6, 8]);
    });

    it('should chain flatten with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]);
      const result = a.reshape([2, 2, 2]).flatten().reshape([4, 2]);

      expect(result.shape).toEqual([4, 2]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    });

    it('should flatten after operations', () => {
      const a = torch.ones([2, 3]).mul(5);
      const result = a.flatten();

      expect(result.shape).toEqual([6]);
      expect(result.toArray()).toEqual([5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42]);
      const result = a.flatten();

      expect(result.shape).toEqual([1]);
      expect(result.toArray()).toEqual([42]);
    });

    it('should handle already flat tensor', () => {
      const a = torch.tensor([1, 2, 3, 4, 5]);
      const result = a.flatten();

      expect(result.shape).toEqual([5]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([10, 10]);
      const result = a.flatten();

      expect(result.shape).toEqual([100]);
      expect(result.toArray().length).toBe(100);
    });

    it('should handle tensor with dimension size 1', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const b = a.reshape([4, 1]);
      const result = b.flatten();

      expect(result.shape).toEqual([4]);
      expect(result.toArray()).toEqual([1, 2, 3, 4]);
    });
  });
});
