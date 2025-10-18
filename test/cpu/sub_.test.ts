import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: sub_', () => {
  describe('In-place Tensor - Tensor', () => {
    it('should subtract tensor in-place and return same object', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.sub_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'cpu');
      expectTensorValues(a, [4, 4, 4]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([10, 20, 30], { device: 'cpu' });
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });

      a.sub_(b);

      expectTensorValues(a, [9, 18, 27]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.zeros([2, 2], { device: 'cpu' });

      a.sub_(b);

      expectTensorValues(a, [1, 1, 1, 1]);
    });
  });

  describe('In-place Tensor - Scalar', () => {
    it('should subtract positive scalar in-place', () => {
      const a = torch.tensor([10, 20, 30], { device: 'cpu' });
      const result = a.sub_(5);

      expect(result).toBe(a);
      expectTensorValues(a, [5, 15, 25]);
    });

    it('should subtract negative scalar in-place', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      a.sub_(-0.5);

      expectTensorValues(a, [1.5, 1.5, 1.5, 1.5]);
    });

    it('should subtract zero in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      a.sub_(0);

      expectTensorValues(a, [1, 2, 3]);
    });

    it('should subtract decimal scalar in-place', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      a.sub_(2.5);

      expectTensorValues(a, [2.5, 7.5, 12.5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple sub_ operations', () => {
      const a = torch.tensor([10, 10, 10], { device: 'cpu' });
      const result = a.sub_(1).sub_(2).sub_(3);

      expect(result).toBe(a);
      expectTensorValues(a, [4, 4, 4]);
    });

    it('should chain sub_ with other methods', () => {
      const a = torch.tensor([10, 10, 10], { device: 'cpu' });
      a.sub_(5).mul_(2);

      expectTensorValues(a, [10, 10, 10]);
    });
  });
});
