import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: matmul', () => {
  describe('Vector Operations', () => {
    it('should compute dot product of two vectors', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const b = torch.tensor([4, 5, 6], { device: 'cpu' });
      const result = a.matmul(b);

      expectDevice(result, 'cpu');
      // 1*4 + 2*5 + 3*6 = 32
      // Result is a scalar (0-dimensional tensor)
      expect(result.shape).toEqual([]);
      expectTensorValues(result, [32]);
    });

    it('should multiply matrix by vector using ones', () => {
      // Create a 2x3 matrix of ones, then multiply by 2 to get specific values
      const a = torch.ones([2, 3], { device: 'cpu' });
      const b = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.matmul(b);

      expectDevice(result, 'cpu');
      // Each row: 1*1 + 1*2 + 1*3 = 6
      expectTensorValues(result, [6, 6]);
    });
  });

  describe('Matrix Operations', () => {
    it('should multiply two 2D matrices of ones', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const b = torch.ones([3, 2], { device: 'cpu' });
      const result = a.matmul(b);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 2]);
      // Each element: 1*1 + 1*1 + 1*1 = 3
      expectTensorValues(result, [3, 3, 3, 3]);
    });

    it('should handle identity-like matrix multiplication', () => {
      const a = torch.ones([2, 2], { device: 'cpu' }).mul(2);
      const b = torch.ones([2, 2], { device: 'cpu' });
      const result = a.matmul(b);

      // [[2, 2], [2, 2]] @ [[1, 1], [1, 1]] = [[4, 4], [4, 4]]
      expectTensorValues(result, [4, 4, 4, 4]);
    });

    it('should handle multiplication with zeros', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const zeros = torch.zeros([2, 2], { device: 'cpu' });
      const result = a.matmul(zeros);

      expectTensorValues(result, [0, 0, 0, 0]);
    });
  });

  describe('Different Shapes', () => {
    it('should multiply 2x3 by 3x2 matrices', () => {
      const a = torch.ones([2, 3], { device: 'cpu' }).mul(2);
      const b = torch.ones([3, 2], { device: 'cpu' });
      const result = a.matmul(b);

      expect(result.shape).toEqual([2, 2]);
      // [[2, 2, 2], [2, 2, 2]] @ [[1, 1], [1, 1], [1, 1]] = [[6, 6], [6, 6]]
      expectTensorValues(result, [6, 6, 6, 6]);
    });

    it('should multiply 1x3 by 3x1 matrices', () => {
      const a = torch.ones([1, 3], { device: 'cpu' });
      const b = torch.ones([3, 1], { device: 'cpu' });
      const result = a.matmul(b);

      expect(result.shape).toEqual([1, 1]);
      expectTensorValues(result, [3]);
    });

    it('should multiply 3x3 by 3x3 matrices', () => {
      const a = torch.ones([3, 3], { device: 'cpu' });
      const b = torch.ones([3, 3], { device: 'cpu' }).mul(2);
      const result = a.matmul(b);

      expect(result.shape).toEqual([3, 3]);
      // Each element: 1*2 + 1*2 + 1*2 = 6
      expectTensorValues(result, [6, 6, 6, 6, 6, 6, 6, 6, 6]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.matmul()', () => {
      const a = torch.ones([2, 2], { device: 'cpu' }).mul(2);
      const b = torch.ones([2, 2], { device: 'cpu' });
      const result = torch.matmul(a, b);

      expectTensorValues(result, [4, 4, 4, 4]);
    });

    it('should work with torch.matmul() for vectors', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const b = torch.tensor([4, 5, 6], { device: 'cpu' });
      const result = torch.matmul(a, b);

      expectTensorValues(result, [32]);
    });
  });

  describe('Chaining', () => {
    it('should chain matmul operations', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });
      const c = torch.ones([2, 2], { device: 'cpu' }).mul(2);
      const result = a.matmul(b).matmul(c);

      // [[1, 1], [1, 1]] @ [[1, 1], [1, 1]] = [[2, 2], [2, 2]]
      // [[2, 2], [2, 2]] @ [[2, 2], [2, 2]] = [[8, 8], [8, 8]]
      expectTensorValues(result, [8, 8, 8, 8]);
    });

    it('should chain matmul with other methods', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });
      const result = a.matmul(b).add(1);

      // [[1, 1], [1, 1]] @ [[1, 1], [1, 1]] = [[2, 2], [2, 2]]
      // [[2, 2], [2, 2]] + 1 = [[3, 3], [3, 3]]
      expectTensorValues(result, [3, 3, 3, 3]);
    });
  });
});
