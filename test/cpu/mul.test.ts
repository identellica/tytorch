import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: mul', () => {
  describe('Tensor * Tensor', () => {
    it('should multiply two tensors element-wise', () => {
      const a = torch.tensor([2, 3, 4], { device: 'cpu' });
      const b = torch.tensor([5, 6, 7], { device: 'cpu' });
      const result = a.mul(b);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [10, 18, 28]);
    });

    it('should multiply tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'cpu' }).mul(2);
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.mul(b);

      expectTensorValues(result, [2, 4, 6, 2, 4, 6]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'cpu' }).mul(5);
      const b = torch.zeros([2, 2], { device: 'cpu' });
      const result = a.mul(b);

      expectTensorValues(result, [0, 0, 0, 0]);
    });
  });

  describe('Tensor * Scalar', () => {
    it('should multiply tensor by positive scalar', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.mul(5);

      expectTensorValues(result, [5, 10, 15]);
    });

    it('should multiply tensor by negative scalar', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.mul(-2);

      expectTensorValues(result, [-2, -4, -6]);
    });

    it('should multiply tensor by zero', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.mul(0);

      expectTensorValues(result, [0, 0, 0]);
    });

    it('should multiply tensor by decimal scalar', () => {
      const a = torch.tensor([2, 4, 6], { device: 'cpu' });
      const result = a.mul(0.5);

      expectTensorValues(result, [1, 2, 3]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.mul()', () => {
      const a = torch.tensor([2, 3, 4], { device: 'cpu' });
      const b = torch.tensor([5, 6, 7], { device: 'cpu' });
      const result = torch.mul(a, b);

      expectTensorValues(result, [10, 18, 28]);
    });

    it('should work with torch.mul() and scalar', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = torch.mul(a, 5);

      expectTensorValues(result, [5, 10, 15]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple mul operations', () => {
      const a = torch.tensor([2, 2, 2], { device: 'cpu' });
      const result = a.mul(2).mul(3).mul(4);

      expectTensorValues(result, [48, 48, 48]);
    });
  });
});
