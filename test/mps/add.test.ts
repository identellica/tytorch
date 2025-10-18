import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice, expectShape } from '../helpers/assertions.js';

describe('MPS: add', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS add tests');
    }
  });

  describe('Tensor + Tensor', () => {
    it('should add two tensors on MPS', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = torch.ones([2, 2], { device: 'mps' });
      const c = a.add(b);

      expectDevice(c, 'mps');
      expectShape(c, [2, 2]);

      // Move to CPU for comparison
      expectTensorValues(c.cpu(), [2, 2, 2, 2]);
    });

    it('should add tensors with different shapes (broadcasting)', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const b = torch.ones([2, 3], { device: 'mps' });
      const c = a.add(b);

      expectDevice(c, 'mps');
      expectTensorValues(c.cpu(), [2, 2, 2, 2, 2, 2]);
    });

    it('should work with zeros', () => {
      const a = torch.zeros([3, 3], { device: 'mps' });
      const b = torch.ones([3, 3], { device: 'mps' });
      const c = a.add(b);

      expectTensorValues(c.cpu(), [1, 1, 1, 1, 1, 1, 1, 1, 1]);
    });
  });

  describe('Tensor + Scalar', () => {
    it('should add positive scalar to tensor on MPS', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const b = a.add(5);

      expectDevice(b, 'mps');
      expectShape(b, [2, 3]);
      expectTensorValues(b.cpu(), [6, 6, 6, 6, 6, 6]);
    });

    it('should add negative scalar to tensor', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = a.add(-0.5);

      expectTensorValues(b.cpu(), [0.5, 0.5, 0.5, 0.5]);
    });

    it('should add zero to tensor', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const b = a.add(0);

      expectTensorValues(b.cpu(), [1, 2, 3]);
    });

    it('should add decimal scalar', () => {
      const a = torch.zeros([2, 2], { device: 'mps' });
      const b = a.add(3.14);

      expectTensorValues(b.cpu(), [3.14, 3.14, 3.14, 3.14]);
    });
  });

  describe('Functional API', () => {
    it('should work with torch.add()', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = torch.ones([2, 2], { device: 'mps' });
      const c = torch.add(a, b);

      expectDevice(c, 'mps');
      expectTensorValues(c.cpu(), [2, 2, 2, 2]);
    });

    it('should work with torch.add() and scalar', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const b = torch.add(a, 10);

      expectTensorValues(b.cpu(), [11, 11, 11, 11]);
    });
  });

  describe('Chaining', () => {
    it('should chain multiple add operations', () => {
      const a = torch.ones([2, 2], { device: 'mps' });
      const result = a.add(1).add(2).add(3);

      expectTensorValues(result.cpu(), [7, 7, 7, 7]);
    });
  });
});
