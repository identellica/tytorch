import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues } from '../helpers/assertions.js';

describe('Unit: permute', () => {
  describe('Basic Permutation', () => {
    it('should permute 2D tensor (transpose rows and columns)', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const result = a.permute([1, 0]);

      expect(result.shape).toEqual([3, 2]);
      expectTensorValues(result, [1, 4, 2, 5, 3, 6]);
    });

    it('should permute 3D tensor rotating dimensions forward', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.permute([1, 2, 0]);

      expect(result.shape).toEqual([3, 4, 2]);
    });

    it('should permute 3D tensor rotating dimensions backward', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.permute([2, 0, 1]);

      expect(result.shape).toEqual([4, 2, 3]);
    });

    it('should permute 3D tensor swapping first and last', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.permute([2, 1, 0]);

      expect(result.shape).toEqual([4, 3, 2]);
    });

    it('should permute 4D tensor', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.permute([3, 1, 0, 2]);

      expect(result.shape).toEqual([5, 3, 2, 4]);
    });

    it('should permute 5D tensor', () => {
      const a = torch.ones([2, 3, 4, 5, 6]);
      const result = a.permute([4, 2, 0, 3, 1]);

      expect(result.shape).toEqual([6, 4, 2, 5, 3]);
    });
  });

  describe('Identity Permutation', () => {
    it('should handle identity permutation (no change)', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.permute([0, 1, 2]);

      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should handle identity permutation on 4D tensor', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.permute([0, 1, 2, 3]);

      expect(result.shape).toEqual([2, 3, 4, 5]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after permuting 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4]).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result, [1, 3, 2, 4]);
    });

    it('should preserve values with complex permutation', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]).reshape([2, 2, 2]);
      const result = a.permute([2, 0, 1]);

      expect(result.shape).toEqual([2, 2, 2]);
      // Verify data is correctly rearranged
      expectTensorValues(result, [1, 3, 5, 7, 2, 4, 6, 8]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result, [-1, -3, -2, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result, [1.5, 3.5, 2.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([2, 3]);
      const result = a.permute([1, 0]);

      expectTensorValues(result, [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Equivalence to Transpose', () => {
    it('should be equivalent to transpose for 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const transposed = a.transpose(0, 1);
      const permuted = a.permute([1, 0]);

      expect(permuted.shape).toEqual(transposed.shape);
      expectTensorValues(permuted, transposed.toArray() as number[]);
    });

    it('should be equivalent to transpose for swapping last two dims', () => {
      const a = torch.ones([2, 3, 4]);
      const transposed = a.transpose(1, 2);
      const permuted = a.permute([0, 2, 1]);

      expect(permuted.shape).toEqual(transposed.shape);
    });
  });

  describe('Common Use Cases', () => {
    it('should reorder batch dimensions (NCHW to NHWC)', () => {
      // Common in image processing: Batch, Channel, Height, Width -> Batch, Height, Width, Channel
      const nchw = torch.ones([8, 3, 224, 224]); // Batch=8, Channels=3, H=224, W=224
      const nhwc = nchw.permute([0, 2, 3, 1]);

      expect(nhwc.shape).toEqual([8, 224, 224, 3]);
    });

    it('should reorder attention dimensions', () => {
      // Common in transformers: Batch, Sequence, Heads, Features -> Batch, Heads, Sequence, Features
      const a = torch.ones([8, 10, 3, 256]); // Batch=8, Seq=10, Heads=3, Features=256
      const result = a.permute([0, 2, 1, 3]);

      expect(result.shape).toEqual([8, 3, 10, 256]);
    });

    it('should prepare tensor for matrix multiplication', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.permute([0, 1, 3, 2]); // Swap last two dimensions

      expect(result.shape).toEqual([2, 3, 5, 4]);
    });
  });

  describe('Chaining', () => {
    it('should chain permute with arithmetic operations', () => {
      const a = torch.tensor([1, 2, 3, 4]).reshape([2, 2]);
      const result = a.permute([1, 0]).mul(2);

      expectTensorValues(result, [2, 6, 4, 8]);
    });

    it('should chain multiple permutations', () => {
      const a = torch.ones([2, 3, 4, 5]);
      const result = a.permute([1, 0, 2, 3]).permute([2, 1, 0, 3]);

      expect(result.shape).toEqual([4, 2, 3, 5]);
    });

    it('should chain permute with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const result = a.permute([1, 0]).reshape([6]);

      expect(result.shape).toEqual([6]);
    });

    it('should chain with other shape operations', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.permute([2, 0, 1]).unsqueeze(0);

      expect(result.shape).toEqual([1, 4, 2, 3]);
    });
  });

  describe('Inverse Permutation', () => {
    it('should be reversible (apply inverse permutation)', () => {
      const original = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
      const permuted = original.permute([1, 0]);
      const restored = permuted.permute([1, 0]); // Inverse of [1, 0] is [1, 0]

      expect(restored.shape).toEqual(original.shape);
      expectTensorValues(restored, [1, 2, 3, 4, 5, 6]);
    });

    it('should be reversible with 3D rotation', () => {
      const original = torch.ones([2, 3, 4]);
      const permuted = original.permute([1, 2, 0]); // [0,1,2] -> [1,2,0]
      const restored = permuted.permute([2, 0, 1]); // [1,2,0] -> [0,1,2]

      expect(restored.shape).toEqual(original.shape);
    });
  });

  describe('Edge Cases', () => {
    it('should handle large tensors', () => {
      const a = torch.ones([100, 50, 20]);
      const result = a.permute([2, 0, 1]);

      expect(result.shape).toEqual([20, 100, 50]);
    });

    it('should handle tensors with dimension size 1', () => {
      const a = torch.ones([1, 5, 1, 3]);
      const result = a.permute([3, 1, 0, 2]);

      expect(result.shape).toEqual([3, 5, 1, 1]);
    });

    it('should handle 6D tensor', () => {
      const a = torch.ones([2, 3, 4, 5, 6, 7]);
      const result = a.permute([5, 3, 1, 0, 4, 2]);

      expect(result.shape).toEqual([7, 5, 3, 2, 6, 4]);
    });
  });
});
