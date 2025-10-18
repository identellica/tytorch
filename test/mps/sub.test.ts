import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: sub', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS sub tests');
    }
  });

  describe('Tensor - Tensor', () => {
    it('should subtract two tensors on MPS', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const b = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.sub(b);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [4, 4, 4]);
    });

    it('should subtract tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const b = torch.ones([3], { device: 'mps' });
      const result = a.sub(b);

      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0]);
    });

    it('should work with zeros', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = torch.zeros([2, 2], { device: 'mps' });
      const result = a.sub(b);

      expectTensorValues(result.cpu(), [1, 1, 1, 1]);
    });
  });

  describe('Tensor - Scalar', () => {
    it('should subtract positive scalar from tensor on MPS', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const result = a.sub(2);

      expectTensorValues(result.cpu(), [3, 4, 5]);
    });

    it('should subtract negative scalar from tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.sub(-1);

      expectTensorValues(result.cpu(), [2, 3, 4]);
    });

    it('should subtract zero from tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.sub(0);

      expectTensorValues(result.cpu(), [1, 2, 3]);
    });

    it('should subtract decimal scalar from tensor', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const result = a.sub(2.5);

      expectTensorValues(result.cpu(), [2.5, 3.5, 4.5]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.sub()', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const b = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = torch.sub(a, b);

      expectTensorValues(result.cpu(), [4, 4, 4]);
    });

    it('should work with torch.sub() and scalar', () => {
      const a = torch.tensor([5, 6, 7], { device: 'mps' });
      const result = torch.sub(a, 2);

      expectTensorValues(result.cpu(), [3, 4, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple sub operations', () => {
      const a = torch.tensor([10, 10, 10], { device: 'mps' });
      const result = a.sub(1).sub(2).sub(3);

      expectTensorValues(result.cpu(), [4, 4, 4]);
    });
  });
});
