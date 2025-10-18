import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: mean', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS mean tests');
    }
  });

  describe('Basic Mean Operations', () => {
    it('should compute mean of all elements of a 1D tensor on MPS', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'mps' });
      const result = a.mean();

      expectDevice(result, 'mps');
      // (1 + 2 + 3 + 4 + 5) / 5 = 15 / 5 = 3
      expectTensorValues(result.cpu(), [3]);
    });

    it('should compute mean of all elements of a 2D tensor', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.mean();

      expectDevice(result, 'mps');
      // 6 ones / 6 = 1
      expectTensorValues(result.cpu(), [1]);
    });

    it('should compute mean of all elements of a 3D tensor', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.mean();

      expectDevice(result, 'mps');
      // 24 ones / 24 = 1
      expectTensorValues(result.cpu(), [1]);
    });
  });

  describe('Mean with Different Values', () => {
    it('should compute mean of positive values', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'mps' });
      const result = a.mean();

      // (10 + 20 + 30 + 40) / 4 = 100 / 4 = 25
      expectTensorValues(result.cpu(), [25]);
    });

    it('should compute mean of negative values', () => {
      const a = torch.tensor([-2, -4, -6, -8], { device: 'mps' });
      const result = a.mean();

      // (-2 + -4 + -6 + -8) / 4 = -20 / 4 = -5
      expectTensorValues(result.cpu(), [-5]);
    });

    it('should compute mean of mixed positive and negative values', () => {
      const a = torch.tensor([10, -5, 15, -10], { device: 'mps' });
      const result = a.mean();

      // (10 + -5 + 15 + -10) / 4 = 10 / 4 = 2.5
      expectTensorValues(result.cpu(), [2.5]);
    });

    it('should compute mean of zeros', () => {
      const a = torch.zeros([3, 3], { device: 'mps' });
      const result = a.mean();

      expectTensorValues(result.cpu(), [0]);
    });

    it('should compute mean of decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' });
      const result = a.mean();

      // (1.5 + 2.5 + 3.5 + 4.5) / 4 = 12 / 4 = 3
      expectTensorValues(result.cpu(), [3]);
    });
  });

  describe('Mean with Scaled Tensors', () => {
    it('should compute mean of tensor after multiplication', () => {
      const a = torch.ones([2, 2], { device: 'mps' }).mul(5);
      const result = a.mean();

      // 4 elements of value 5, mean = 5
      expectTensorValues(result.cpu(), [5]);
    });

    it('should compute mean of tensor after addition', () => {
      const a = torch.ones([4], { device: 'mps' }).add(3);
      const result = a.mean();

      // Each element is 4, mean = 4
      expectTensorValues(result.cpu(), [4]);
    });

    it('should compute mean of tensor with different values', () => {
      const a = torch.ones([3], { device: 'mps' }).mul(torch.tensor([2, 4, 6], { device: 'mps' }));
      const result = a.mean();

      // [2, 4, 6], mean = (2 + 4 + 6) / 3 = 12 / 3 = 4
      expectTensorValues(result.cpu(), [4]);
    });
  });

  describe('Chaining', () => {
    it('should chain mean with other methods', () => {
      const a = torch.ones([2, 2], { device: 'mps' }).mul(10);
      const result = a.mean().add(5);

      // Mean = 10, then + 5 = 15
      expectTensorValues(result.cpu(), [15]);
    });

    it('should chain operations before mean', () => {
      const a = torch.ones([4], { device: 'mps' }).mul(2).add(2);
      const result = a.mean();

      // Each element: 1 * 2 + 2 = 4, mean = 4
      expectTensorValues(result.cpu(), [4]);
    });
  });

  describe('Edge Cases', () => {
    it('should compute mean of single element tensor', () => {
      const a = torch.tensor([42], { device: 'mps' });
      const result = a.mean();

      expectTensorValues(result.cpu(), [42]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([10, 10], { device: 'mps' }).mul(3);
      const result = a.mean();

      // 100 elements of value 3, mean = 3
      expectTensorValues(result.cpu(), [3]);
    });

    it('should compute mean correctly for non-uniform values', () => {
      const a = torch.tensor([1, 1, 1, 100], { device: 'mps' });
      const result = a.mean();

      // (1 + 1 + 1 + 100) / 4 = 103 / 4 = 25.75
      expectTensorValues(result.cpu(), [25.75]);
    });
  });
});
