import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: permute', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS permute tests');
    }
  });

  describe('Basic Permutation', () => {
    it('should permute 2D tensor on MPS (transpose rows and columns)', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' }).reshape([2, 3]);
      const result = a.permute([1, 0]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([3, 2]);
      expectTensorValues(result.cpu(), [1, 4, 2, 5, 3, 6]);
    });

    it('should permute 3D tensor rotating dimensions forward', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.permute([1, 2, 0]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([3, 4, 2]);
    });

    it('should permute 3D tensor rotating dimensions backward', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.permute([2, 0, 1]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 2, 3]);
    });

    it('should permute 3D tensor swapping first and last', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.permute([2, 1, 0]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 3, 2]);
    });

    it('should permute 4D tensor', () => {
      const a = torch.ones([2, 3, 4, 5], { device: 'mps' });
      const result = a.permute([3, 1, 0, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([5, 3, 2, 4]);
    });
  });

  describe('Identity Permutation', () => {
    it('should handle identity permutation (no change)', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.permute([0, 1, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 3, 4]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after permuting 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' }).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result.cpu(), [1, 3, 2, 4]);
    });

    it('should preserve values with complex permutation', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'mps' }).reshape([2, 2, 2]);
      const result = a.permute([2, 0, 1]);

      expect(result.shape).toEqual([2, 2, 2]);
      expectTensorValues(result.cpu(), [1, 3, 5, 7, 2, 4, 6, 8]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' }).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result.cpu(), [-1, -3, -2, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' }).reshape([2, 2]);
      const result = a.permute([1, 0]);

      expectTensorValues(result.cpu(), [1.5, 3.5, 2.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([2, 3], { device: 'mps' });
      const result = a.permute([1, 0]);

      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Equivalence to Transpose', () => {
    it('should be equivalent to transpose for 2D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' }).reshape([2, 3]);
      const transposed = a.transpose(0, 1);
      const permuted = a.permute([1, 0]);

      expectDevice(permuted, 'mps');
      expect(permuted.shape).toEqual(transposed.shape);
      expectTensorValues(permuted.cpu(), transposed.cpu().toArray() as number[]);
    });

    it('should be equivalent to transpose for swapping last two dims', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const transposed = a.transpose(1, 2);
      const permuted = a.permute([0, 2, 1]);

      expectDevice(permuted, 'mps');
      expect(permuted.shape).toEqual(transposed.shape);
    });
  });

  describe('Common Use Cases', () => {
    it('should reorder batch dimensions (NCHW to NHWC)', () => {
      const nchw = torch.ones([8, 3, 224, 224], { device: 'mps' });
      const nhwc = nchw.permute([0, 2, 3, 1]);

      expectDevice(nhwc, 'mps');
      expect(nhwc.shape).toEqual([8, 224, 224, 3]);
    });

    it('should reorder attention dimensions', () => {
      const a = torch.ones([8, 10, 3, 256], { device: 'mps' });
      const result = a.permute([0, 2, 1, 3]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([8, 3, 10, 256]);
    });
  });

  describe('After MPS Operations', () => {
    it('should permute after MPS arithmetic', () => {
      const a = torch.ones([2, 3], { device: 'mps' }).mul(5);
      const result = a.permute([1, 0]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([3, 2]);
      expectTensorValues(result.cpu(), [5, 5, 5, 5, 5, 5]);
    });

    it('should permute after chained operations', () => {
      const a = torch.ones([2, 3], { device: 'mps' }).mul(2).add(3);
      const result = a.permute([1, 0]);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain permute with MPS operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' }).reshape([2, 2]);
      const result = a.permute([1, 0]).mul(2);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [2, 6, 4, 8]);
    });

    it('should chain multiple permutations', () => {
      const a = torch.ones([2, 3, 4, 5], { device: 'mps' });
      const result = a.permute([1, 0, 2, 3]).permute([2, 1, 0, 3]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 2, 3, 5]);
    });

    it('should chain permute with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' }).reshape([2, 3]);
      const result = a.permute([1, 0]).reshape([6]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6]);
    });

    it('should chain with other shape operations', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.permute([2, 0, 1]).unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 4, 2, 3]);
    });

    it('should chain permute with device transfer', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' }).reshape([2, 2]);
      const result = a.mps().permute([1, 0]).cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 3, 2, 4]);
    });
  });

  describe('Inverse Permutation', () => {
    it('should be reversible (apply inverse permutation)', () => {
      const original = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' }).reshape([2, 3]);
      const permuted = original.permute([1, 0]);
      const restored = permuted.permute([1, 0]);

      expectDevice(restored, 'mps');
      expect(restored.shape).toEqual(original.shape);
      expectTensorValues(restored.cpu(), [1, 2, 3, 4, 5, 6]);
    });

    it('should be reversible with 3D rotation', () => {
      const original = torch.ones([2, 3, 4], { device: 'mps' });
      const permuted = original.permute([1, 2, 0]);
      const restored = permuted.permute([2, 0, 1]);

      expectDevice(restored, 'mps');
      expect(restored.shape).toEqual(original.shape);
    });
  });

  describe('Edge Cases', () => {
    it('should handle large tensors', () => {
      const a = torch.ones([100, 50, 20], { device: 'mps' });
      const result = a.permute([2, 0, 1]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([20, 100, 50]);
    });

    it('should handle tensors with dimension size 1', () => {
      const a = torch.ones([1, 5, 1, 3], { device: 'mps' });
      const result = a.permute([3, 1, 0, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([3, 5, 1, 1]);
    });

    it('should handle non-square matrices', () => {
      const a = torch.ones([3, 7, 5], { device: 'mps' });
      const result = a.permute([1, 2, 0]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([7, 5, 3]);
    });
  });
});
