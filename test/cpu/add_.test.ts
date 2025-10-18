import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: add_', () => {
  describe('In-place Tensor + Tensor', () => {
    it('should add tensor in-place and return same object', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });
      const result = a.add_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'cpu');
      expectTensorValues(a, [2, 2, 2, 2]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const b = torch.tensor([4, 5, 6], { device: 'cpu' });

      a.add_(b);

      expectTensorValues(a, [5, 7, 9]);
    });

    it('should work with zeros', () => {
      const a = torch.zeros([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });

      a.add_(b);

      expectTensorValues(a, [1, 1, 1, 1]);
    });
  });

  describe('In-place Tensor + Scalar', () => {
    it('should add positive scalar in-place', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const result = a.add_(5);

      expect(result).toBe(a);
      expectTensorValues(a, [6, 6, 6, 6, 6, 6]);
    });

    it('should add negative scalar in-place', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      a.add_(-0.5);

      expectTensorValues(a, [0.5, 0.5, 0.5, 0.5]);
    });

    it('should add zero in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      a.add_(0);

      expectTensorValues(a, [1, 2, 3]);
    });

    it('should add decimal scalar in-place', () => {
      const a = torch.zeros([2, 2], { device: 'cpu' });
      a.add_(2.5);

      expectTensorValues(a, [2.5, 2.5, 2.5, 2.5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple add_ operations', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.add_(1).add_(2).add_(3);

      expect(result).toBe(a);
      expectTensorValues(a, [7, 7, 7, 7]);
    });

    it('should chain add_ with other methods', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      a.add_(5).mul_(2);

      expectTensorValues(a, [12, 12, 12, 12]);
    });
  });
});
