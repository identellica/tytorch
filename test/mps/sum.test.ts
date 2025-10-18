import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: sum', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS sum tests');
    }
  });

  describe('Basic Sum Operations', () => {
    it('should sum all elements of a 1D tensor on MPS', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'mps' });
      const result = a.sum();

      expectDevice(result, 'mps');
      // 1 + 2 + 3 + 4 + 5 = 15
      expectTensorValues(result.cpu(), [15]);
    });

    it('should sum all elements of a 2D tensor', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.sum();

      expectDevice(result, 'mps');
      // 6 ones = 6
      expectTensorValues(result.cpu(), [6]);
    });

    it('should sum all elements of a 3D tensor', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.sum();

      expectDevice(result, 'mps');
      // 2 * 3 * 4 = 24 ones
      expectTensorValues(result.cpu(), [24]);
    });
  });

  describe('Sum with Different Values', () => {
    it('should sum positive values', () => {
      const a = torch.tensor([10, 20, 30], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [60]);
    });

    it('should sum negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [-10]);
    });

    it('should sum mixed positive and negative values', () => {
      const a = torch.tensor([5, -3, 10, -7], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [5]);
    });

    it('should sum zeros', () => {
      const a = torch.zeros([3, 3], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [0]);
    });

    it('should sum decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [7.5]);
    });
  });

  describe('Sum with Scaled Tensors', () => {
    it('should sum tensor after multiplication', () => {
      const a = torch.ones([2, 2], { device: 'mps' }).mul(5);
      const result = a.sum();

      // 4 elements * 5 = 20
      expectTensorValues(result.cpu(), [20]);
    });

    it('should sum tensor after addition', () => {
      const a = torch.ones([3], { device: 'mps' }).add(2);
      const result = a.sum();

      // Each element is 3, sum = 9
      expectTensorValues(result.cpu(), [9]);
    });
  });

  describe('Chaining', () => {
    it('should chain sum with other methods', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const result = a.sum().add(10);

      // Sum = 4, then + 10 = 14
      expectTensorValues(result.cpu(), [14]);
    });

    it('should chain operations before sum', () => {
      const a = torch.ones([3], { device: 'mps' }).mul(2).add(1);
      const result = a.sum();

      // Each element: 1 * 2 + 1 = 3, sum = 9
      expectTensorValues(result.cpu(), [9]);
    });
  });

  describe('Edge Cases', () => {
    it('should sum single element tensor', () => {
      const a = torch.tensor([42], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [42]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([10, 10], { device: 'mps' });
      const result = a.sum();

      expectTensorValues(result.cpu(), [100]);
    });
  });
});
