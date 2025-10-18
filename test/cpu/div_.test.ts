import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: div_', () => {
  describe('In-place Tensor / Tensor', () => {
    it('should divide tensor in-place and return same object', () => {
      const a = torch.tensor([10, 18, 28], { device: 'cpu' });
      const b = torch.tensor([2, 3, 4], { device: 'cpu' });
      const result = a.div_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'cpu');
      expectTensorValues(a, [5, 6, 7]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([20, 30, 40], { device: 'cpu' });
      const b = torch.tensor([2, 3, 4], { device: 'cpu' });

      a.div_(b);

      expectTensorValues(a, [10, 10, 10]);
    });

    it('should handle division by ones', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      const b = torch.ones([3], { device: 'cpu' });

      a.div_(b);

      expectTensorValues(a, [5, 10, 15]);
    });
  });

  describe('In-place Tensor / Scalar', () => {
    it('should divide by positive scalar in-place', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      const result = a.div_(5);

      expect(result).toBe(a);
      expectTensorValues(a, [1, 2, 3]);
    });

    it('should divide by negative scalar in-place', () => {
      const a = torch.tensor([2, 4, 6], { device: 'cpu' });
      a.div_(-2);

      expectTensorValues(a, [-1, -2, -3]);
    });

    it('should divide by one in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      a.div_(1);

      expectTensorValues(a, [1, 2, 3]);
    });

    it('should divide by decimal scalar in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      a.div_(2);

      expectTensorValues(a, [0.5, 1, 1.5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple div_ operations', () => {
      const a = torch.tensor([48, 48, 48], { device: 'cpu' });
      const result = a.div_(2).div_(3).div_(4);

      expect(result).toBe(a);
      expectTensorValues(a, [2, 2, 2]);
    });

    it('should chain div_ with other methods', () => {
      const a = torch.tensor([20, 20, 20], { device: 'cpu' });
      a.div_(2).sub_(5);

      expectTensorValues(a, [5, 5, 5]);
    });
  });
});
