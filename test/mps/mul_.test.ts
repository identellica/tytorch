import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: mul_', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS mul_ tests');
    }
  });

  describe('In-place Tensor * Tensor', () => {
    it('should multiply tensor in-place on MPS and return same object', () => {
      const a = torch.tensor([2, 3, 4], { device: 'mps' });
      const b = torch.tensor([5, 6, 7], { device: 'mps' });
      const result = a.mul_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'mps');
      expectTensorValues(a.cpu(), [10, 18, 28]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([2, 3, 4], { device: 'mps' });
      const b = torch.tensor([2, 2, 2], { device: 'mps' });

      a.mul_(b);

      expectTensorValues(a.cpu(), [4, 6, 8]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'mps' }).mul(5);
      const b = torch.zeros([2, 2], { device: 'mps' });

      a.mul_(b);

      expectTensorValues(a.cpu(), [0, 0, 0, 0]);
    });
  });

  describe('In-place Tensor * Scalar', () => {
    it('should multiply by positive scalar in-place on MPS', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.mul_(5);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [5, 10, 15]);
    });

    it('should multiply by negative scalar in-place', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      a.mul_(-2);

      expectTensorValues(a.cpu(), [-2, -2, -2, -2]);
    });

    it('should multiply by zero in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      a.mul_(0);

      expectTensorValues(a.cpu(), [0, 0, 0]);
    });

    it('should multiply by decimal scalar in-place', () => {
      const a = torch.tensor([2, 4, 6], { device: 'mps' });
      a.mul_(0.5);

      expectTensorValues(a.cpu(), [1, 2, 3]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple mul_ operations', () => {
      const a = torch.tensor([2, 2, 2], { device: 'mps' });
      const result = a.mul_(2).mul_(3).mul_(4);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [48, 48, 48]);
    });

    it('should chain mul_ with other methods', () => {
      const a = torch.tensor([2, 2, 2], { device: 'mps' });
      a.mul_(5).add_(10);

      expectTensorValues(a.cpu(), [20, 20, 20]);
    });
  });
});
