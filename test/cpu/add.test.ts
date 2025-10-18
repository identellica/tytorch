import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice, expectShape } from '../helpers/assertions.js';

describe('CPU: add', () => {
  describe('Tensor + Tensor', () => {
    it('should add two tensors', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });
      const c = a.add(b);

      expectDevice(c, 'cpu');
      expectShape(c, [2, 2]);
      expectTensorValues(c, [2, 2, 2, 2]);
    });

    it('should add tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const b = torch.ones([2, 3], { device: 'cpu' });
      const c = a.add(b);

      expectDevice(c, 'cpu');
      expectTensorValues(c, [2, 2, 2, 2, 2, 2]);
    });

    it('should work with zeros', () => {
      const a = torch.zeros([3, 3], { device: 'cpu' });
      const b = torch.ones([3, 3], { device: 'cpu' });
      const c = a.add(b);

      expectTensorValues(c, [1, 1, 1, 1, 1, 1, 1, 1, 1]);
    });
  });

  describe('Tensor + Scalar', () => {
    it('should add positive scalar to tensor', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const b = a.add(5);

      expectDevice(b, 'cpu');
      expectShape(b, [2, 3]);
      expectTensorValues(b, [6, 6, 6, 6, 6, 6]);
    });

    it('should add negative scalar to tensor', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = a.add(-0.5);

      expectTensorValues(b, [0.5, 0.5, 0.5, 0.5]);
    });

    it('should add zero to tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const b = a.add(0);

      expectTensorValues(b, [1, 2, 3]);
    });

    it('should add decimal scalar', () => {
      const a = torch.zeros([2, 2], { device: 'cpu' });
      const b = a.add(3.14);

      expectTensorValues(b, [3.14, 3.14, 3.14, 3.14]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.add()', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.ones([2, 2], { device: 'cpu' });
      const c = torch.add(a, b);

      expectDevice(c, 'cpu');
      expectTensorValues(c, [2, 2, 2, 2]);
    });

    it('should work with torch.add() and scalar', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const b = torch.add(a, 10);

      expectTensorValues(b, [11, 11, 11, 11]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple add operations', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.add(1).add(2).add(3);

      expectTensorValues(result, [7, 7, 7, 7]);
    });
  });
});
