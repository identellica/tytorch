import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: div', () => {
  describe('Tensor / Tensor', () => {
    it('should divide two tensors element-wise', () => {
      const a = torch.tensor([10, 18, 28], { device: 'cpu' });
      const b = torch.tensor([2, 3, 4], { device: 'cpu' });
      const result = a.div(b);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 6, 7]);
    });

    it('should divide tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'cpu' }).mul(6);
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.div(b);

      expectTensorValues(result, [6, 3, 2, 6, 3, 2]);
    });

    it('should handle division by ones', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      const b = torch.ones([3], { device: 'cpu' });
      const result = a.div(b);

      expectTensorValues(result, [5, 10, 15]);
    });
  });

  describe('Tensor / Scalar', () => {
    it('should divide tensor by positive scalar', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      const result = a.div(5);

      expectTensorValues(result, [1, 2, 3]);
    });

    it('should divide tensor by negative scalar', () => {
      const a = torch.tensor([2, 4, 6], { device: 'cpu' });
      const result = a.div(-2);

      expectTensorValues(result, [-1, -2, -3]);
    });

    it('should divide tensor by one', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.div(1);

      expectTensorValues(result, [1, 2, 3]);
    });

    it('should divide tensor by decimal scalar', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.div(2);

      expectTensorValues(result, [0.5, 1, 1.5]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.div()', () => {
      const a = torch.tensor([10, 18, 28], { device: 'cpu' });
      const b = torch.tensor([2, 3, 4], { device: 'cpu' });
      const result = torch.div(a, b);

      expectTensorValues(result, [5, 6, 7]);
    });

    it('should work with torch.div() and scalar', () => {
      const a = torch.tensor([5, 10, 15], { device: 'cpu' });
      const result = torch.div(a, 5);

      expectTensorValues(result, [1, 2, 3]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple div operations', () => {
      const a = torch.tensor([48, 48, 48], { device: 'cpu' });
      const result = a.div(2).div(3).div(4);

      expectTensorValues(result, [2, 2, 2]);
    });
  });
});
