import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: div', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS div tests');
    }
  });

  describe('Tensor / Tensor', () => {
    it('should divide two tensors element-wise on MPS', () => {
      const a = torch.tensor([10, 18, 28], { device: 'mps' });
      const b = torch.tensor([2, 3, 4], { device: 'mps' });
      const result = a.div(b);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 6, 7]);
    });

    it('should divide tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'mps' }).mul(6);
      const b = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.div(b);

      expectTensorValues(result.cpu(), [6, 3, 2, 6, 3, 2]);
    });

    it('should handle division by ones', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      const b = torch.ones([3], { device: 'mps' });
      const result = a.div(b);

      expectTensorValues(result.cpu(), [5, 10, 15]);
    });
  });

  describe('Tensor / Scalar', () => {
    it('should divide tensor by positive scalar on MPS', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      const result = a.div(5);

      expectTensorValues(result.cpu(), [1, 2, 3]);
    });

    it('should divide tensor by negative scalar', () => {
      const a = torch.tensor([2, 4, 6], { device: 'mps' });
      const result = a.div(-2);

      expectTensorValues(result.cpu(), [-1, -2, -3]);
    });

    it('should divide tensor by one', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.div(1);

      expectTensorValues(result.cpu(), [1, 2, 3]);
    });

    it('should divide tensor by decimal scalar', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.div(2);

      expectTensorValues(result.cpu(), [0.5, 1, 1.5]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.div()', () => {
      const a = torch.tensor([10, 18, 28], { device: 'mps' });
      const b = torch.tensor([2, 3, 4], { device: 'mps' });
      const result = torch.div(a, b);

      expectTensorValues(result.cpu(), [5, 6, 7]);
    });

    it('should work with torch.div() and scalar', () => {
      const a = torch.tensor([5, 10, 15], { device: 'mps' });
      const result = torch.div(a, 5);

      expectTensorValues(result.cpu(), [1, 2, 3]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple div operations', () => {
      const a = torch.tensor([48, 48, 48], { device: 'mps' });
      const result = a.div(2).div(3).div(4);

      expectTensorValues(result.cpu(), [2, 2, 2]);
    });
  });
});
