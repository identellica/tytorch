import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: sum', () => {
  describe('Basic Sum Operations', () => {
    it('should sum all elements of a 1D tensor', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'cpu' });
      const result = a.sum();

      expectDevice(result, 'cpu');
      // 1 + 2 + 3 + 4 + 5 = 15
      expectTensorValues(result, [15]);
    });

    it('should sum all elements of a 2D tensor', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const result = a.sum();

      expectDevice(result, 'cpu');
      // 6 ones = 6
      expectTensorValues(result, [6]);
    });

    it('should sum all elements of a 3D tensor', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.sum();

      expectDevice(result, 'cpu');
      // 2 * 3 * 4 = 24 ones
      expectTensorValues(result, [24]);
    });
  });

  describe('Sum with Different Values', () => {
    it('should sum positive values', () => {
      const a = torch.tensor([10, 20, 30], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [60]);
    });

    it('should sum negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [-10]);
    });

    it('should sum mixed positive and negative values', () => {
      const a = torch.tensor([5, -3, 10, -7], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [5]);
    });

    it('should sum zeros', () => {
      const a = torch.zeros([3, 3], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [0]);
    });

    it('should sum decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [7.5]);
    });
  });

  describe('Sum with Scaled Tensors', () => {
    it('should sum tensor after multiplication', () => {
      const a = torch.ones([2, 2], { device: 'cpu' }).mul(5);
      const result = a.sum();

      // 4 elements * 5 = 20
      expectTensorValues(result, [20]);
    });

    it('should sum tensor after addition', () => {
      const a = torch.ones([3], { device: 'cpu' }).add(2);
      const result = a.sum();

      // Each element is 3, sum = 9
      expectTensorValues(result, [9]);
    });
  });

  describe('Chaining', () => {
    it('should chain sum with other methods', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.sum().add(10);

      // Sum = 4, then + 10 = 14
      expectTensorValues(result, [14]);
    });

    it('should chain operations before sum', () => {
      const a = torch.ones([3], { device: 'cpu' }).mul(2).add(1);
      const result = a.sum();

      // Each element: 1 * 2 + 1 = 3, sum = 9
      expectTensorValues(result, [9]);
    });
  });

  describe('Edge Cases', () => {
    it('should sum single element tensor', () => {
      const a = torch.tensor([42], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [42]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([10, 10], { device: 'cpu' });
      const result = a.sum();

      expectTensorValues(result, [100]);
    });
  });
});
