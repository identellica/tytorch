import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: reshape', () => {
  describe('Basic Reshaping', () => {
    it('should reshape 1D to 2D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]);
      const result = a.reshape([2, 3]);

      expect(result.shape).toEqual([2, 3]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6]);
    });

    it('should reshape 2D to 1D (flatten)', () => {
      const a = torch.ones([2, 3]);
      const result = a.reshape([6]);

      expect(result.shape).toEqual([6]);
      expect(result.toArray()).toEqual([1, 1, 1, 1, 1, 1]);
    });

    it('should reshape 2D to different 2D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
      const b = a.reshape([3, 4]);
      const result = b.reshape([6, 2]);

      expect(result.shape).toEqual([6, 2]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    });

    it('should reshape 3D to 2D', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.reshape([6, 4]);

      expect(result.shape).toEqual([6, 4]);
      expect(result.toArray().length).toBe(24);
    });

    it('should reshape 1D to 3D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]);
      const result = a.reshape([2, 2, 2]);

      expect(result.shape).toEqual([2, 2, 2]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after reshaping', () => {
      const a = torch.tensor([10, 20, 30, 40, 50, 60]);
      const result = a.reshape([2, 3]);

      expect(result.toArray()).toEqual([10, 20, 30, 40, 50, 60]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]);
      const result = a.reshape([2, 2]);

      expect(result.toArray()).toEqual([-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]);
      const result = a.reshape([2, 2]);

      expect(result.toArray()).toEqual([1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6]);
      const result = a.reshape([2, 3]);

      expect(result.toArray()).toEqual([0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Single Dimension', () => {
    it('should reshape to single row', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.reshape([1, 4]);

      expect(result.shape).toEqual([1, 4]);
      expect(result.toArray()).toEqual([1, 2, 3, 4]);
    });

    it('should reshape to single column', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.reshape([4, 1]);

      expect(result.shape).toEqual([4, 1]);
      expect(result.toArray()).toEqual([1, 2, 3, 4]);
    });
  });

  describe('Chaining', () => {
    it('should chain reshape with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4]);
      const result = a.reshape([2, 2]).mul(2);

      expect(result.shape).toEqual([2, 2]);
      expect(result.toArray()).toEqual([2, 4, 6, 8]);
    });

    it('should chain multiple reshapes', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]);
      const result = a.reshape([2, 4]).reshape([4, 2]).reshape([8]);

      expect(result.shape).toEqual([8]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42]);
      const result = a.reshape([1, 1]);

      expect(result.shape).toEqual([1, 1]);
      expect(result.toArray()).toEqual([42]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([100]);
      const result = a.reshape([10, 10]);

      expect(result.shape).toEqual([10, 10]);
      expect(result.toArray().length).toBe(100);
    });

    it('should reshape back to original shape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]);
      const b = a.reshape([2, 3]);
      const result = b.reshape([6]);

      expect(result.shape).toEqual([6]);
      expect(result.toArray()).toEqual([1, 2, 3, 4, 5, 6]);
    });
  });
});
