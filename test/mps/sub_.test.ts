import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: sub_', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS sub_ tests');
    }
  });

  describe('In-place Tensor - Tensor', () => {
    it('should subtract tensor in-place on MPS and return same object', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const b = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.sub_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'mps');
      expectTensorValues(a.cpu(), [4, 4, 4]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([10, 20, 30], { device: 'mps' });
      const b = torch.tensor([1, 2, 3], { device: 'mps' });

      a.sub_(b);

      expectTensorValues(a.cpu(), [9, 18, 27]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = torch.zeros([2, 2], { device: 'mps' });

      a.sub_(b);

      expectTensorValues(a.cpu(), [1, 1, 1, 1]);
    });
  });

  describe('In-place Tensor - Scalar', () => {
    it('should subtract positive scalar in-place on MPS', () => {
      const a = torch.tensor([10, 20, 30], { device: 'mps' });
      const result = a.sub_(5);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [5, 15, 25]);
    });

    it('should subtract negative scalar in-place', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      a.sub_(-0.5);

      expectTensorValues(a.cpu(), [1.5, 1.5, 1.5, 1.5]);
    });

    it('should subtract zero in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      a.sub_(0);

      expectTensorValues(a.cpu(), [1, 2, 3]);
    });

    it('should subtract decimal scalar in-place', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      a.sub_(2.5);

      expectTensorValues(a.cpu(), [2.5, 7.5, 12.5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple sub_ operations', () => {
      const a = torch.tensor([10, 10, 10], { device: 'mps' });
      const result = a.sub_(1).sub_(2).sub_(3);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [4, 4, 4]);
    });

    it('should chain sub_ with other methods', () => {
      const a = torch.tensor([10, 10, 10], { device: 'mps' });
      a.sub_(5).mul_(2);

      expectTensorValues(a.cpu(), [10, 10, 10]);
    });
  });
});
