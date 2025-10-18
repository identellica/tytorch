import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: sub', () => {
  describe('Tensor - Tensor', () => {
    it('should subtract two tensors', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.sub(b);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [4, 4, 4]);
    });

    it('should subtract tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const b = torch.ones([3], { device: 'cpu' });
      const result = a.sub(b);

      expectTensorValues(result, [0, 0, 0, 0, 0, 0]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.zeros([2, 2], { device: 'cpu' });
      const result = a.sub(b);

      expectTensorValues(result, [1, 1, 1, 1]);
    });
  });

  describe('Tensor - Scalar', () => {
    it('should subtract positive scalar from tensor', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const result = a.sub(2);

      expectTensorValues(result, [3, 4, 5]);
    });

    it('should subtract negative scalar from tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.sub(-1);

      expectTensorValues(result, [2, 3, 4]);
    });

    it('should subtract zero from tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.sub(0);

      expectTensorValues(result, [1, 2, 3]);
    });

    it('should subtract decimal scalar from tensor', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const result = a.sub(2.5);

      expectTensorValues(result, [2.5, 3.5, 4.5]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.sub()', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = torch.sub(a, b);

      expectTensorValues(result, [4, 4, 4]);
    });

    it('should work with torch.sub() and scalar', () => {
      const a = torch.tensor([5, 6, 7], { device: 'cpu' });
      const result = torch.sub(a, 2);

      expectTensorValues(result, [3, 4, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple sub operations', () => {
      const a = torch.tensor([10, 10, 10], { device: 'cpu' });
      const result = a.sub(1).sub(2).sub(3);

      expectTensorValues(result, [4, 4, 4]);
    });
  });
});
