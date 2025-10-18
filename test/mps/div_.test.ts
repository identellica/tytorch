import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: div_', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS div_ tests');
    }
  });

  describe('In-place Tensor / Tensor', () => {
    it('should divide tensor in-place on MPS and return same object', () => {
      const a = torch.tensor([10, 18, 28], { device: 'mps' });
      const b = torch.tensor([2, 3, 4], { device: 'mps' });
      const result = a.div_(b);

      // Should return same object
      expect(result).toBe(a);
      expectDevice(a, 'mps');
      expectTensorValues(a.cpu(), [5, 6, 7]);
    });

    it('should modify original tensor', () => {
      const a = torch.tensor([20, 30, 40], { device: 'mps' });
      const b = torch.tensor([2, 3, 4], { device: 'mps' });

      a.div_(b);

      expectTensorValues(a.cpu(), [10, 10, 10]);
    });

    it('should handle division by ones', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      const b = torch.ones([3], { device: 'mps' });

      a.div_(b);

      expectTensorValues(a.cpu(), [5, 10, 15]);
    });
  });

  describe('In-place Tensor / Scalar', () => {
    it('should divide by positive scalar in-place on MPS', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      const result = a.div_(5);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [1, 2, 3]);
    });

    it('should divide by negative scalar in-place', () => {
      const a = torch.tensor([2, 4, 6], { device: 'mps' });
      a.div_(-2);

      expectTensorValues(a.cpu(), [-1, -2, -3]);
    });

    it('should divide by one in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      a.div_(1);

      expectTensorValues(a.cpu(), [1, 2, 3]);
    });

    it('should divide by decimal scalar in-place', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      a.div_(2);

      expectTensorValues(a.cpu(), [0.5, 1, 1.5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple div_ operations', () => {
      const a = torch.tensor([48, 48, 48], { device: 'mps' });
      const result = a.div_(2).div_(3).div_(4);

      expect(result).toBe(a);
      expectTensorValues(a.cpu(), [2, 2, 2]);
    });

    it('should chain div_ with other methods', () => {
      const a = torch.tensor([20, 20, 20], { device: 'mps' });
      a.div_(2).sub_(5);

      expectTensorValues(a.cpu(), [5, 5, 5]);
    });
  });
});
