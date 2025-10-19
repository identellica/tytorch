import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: relu', () => {
  describe('Basic ReLU', () => {
    it('should apply ReLU to positive values', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([1.0, 2.0, 3.0]);
    });

    it('should zero out negative values', () => {
      const x = torch.tensor([-1.0, -2.0, -3.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0]);
    });

    it('should handle mixed positive and negative values', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 1.0, 2.0]);
    });

    it('should preserve zero values', () => {
      const x = torch.tensor([0.0, 0.0, 0.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0]);
    });
  });

  describe('ReLU with Different Shapes', () => {
    it('should work with 1D tensors', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0]);
      const y = x.relu();
      expect(y.shape).toEqual([4]);
      expect(y.toArray()).toEqual([0.0, 0.0, 1.0, 2.0]);
    });

    it('should work with 2D tensors', () => {
      const x = torch.ones([2, 3]).mul(-1);  // All -1
      const y = x.relu();
      expect(y.shape).toEqual([2, 3]);
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    });

    it('should work with scalar tensors', () => {
      const x = torch.tensor([5.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([5.0]);
    });
  });

  describe('ReLU with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0], { dtype: 'float32' });
      const y = x.relu();
      expect(y.dtype).toBe('float32');
      expect(y.toArray()).toEqual([0.0, 0.0, 1.0]);
    });

    it('should work with float64', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0], { dtype: 'float64' });
      const y = x.relu();
      expect(y.dtype).toBe('float64');
      expect(y.toArray()).toEqual([0.0, 0.0, 1.0]);
    });
  });

  describe('ReLU with Gradients', () => {
    it('should work with requires_grad=true', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { requires_grad: true });
      const y = x.relu();
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      // Gradient is 0 for negative inputs, 1 for positive inputs
      const gradValues = x.grad!.toArray();
      expect(gradValues[0]).toBe(0.0);  // x=-1, relu'=-0
      expect(gradValues[1]).toBe(0.0);  // x=0, relu'=0
      expect(gradValues[2]).toBe(1.0);  // x=1, relu'=1
      expect(gradValues[3]).toBe(1.0);  // x=2, relu'=1
    });

    it('should compute correct gradients in computation graph', () => {
      const x = torch.tensor([2.0, -3.0], { requires_grad: true });
      const y = x.relu();  // [2.0, 0.0]
      const z = y.mul(2);  // [4.0, 0.0]
      const w = z.sum();   // 4.0

      w.backward();

      expect(x.grad).not.toBe(null);
      // dw/dx = dw/dz * dz/dy * dy/dx
      // For x[0]=2: 1 * 2 * 1 = 2
      // For x[1]=-3: 1 * 2 * 0 = 0 (relu blocks gradient)
      expect(x.grad!.toArray()).toEqual([2.0, 0.0]);
    });
  });

  describe('ReLU is Non-mutating', () => {
    it('should not modify original tensor', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0]);
      const originalValues = x.toArray();
      x.relu();
      expect(x.toArray()).toEqual(originalValues);
    });

    it('should return new tensor', () => {
      const x = torch.tensor([-1.0, 1.0]);
      const y = x.relu();
      expect(y).not.toBe(x);
    });
  });

  describe('ReLU Edge Cases', () => {
    it('should handle large positive values', () => {
      const x = torch.tensor([1000.0, 10000.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([1000.0, 10000.0]);
    });

    it('should handle large negative values', () => {
      const x = torch.tensor([-1000.0, -10000.0]);
      const y = x.relu();
      expect(y.toArray()).toEqual([0.0, 0.0]);
    });

    it('should handle very small values near zero', () => {
      const x = torch.tensor([-0.0001, 0.0001]);
      const y = x.relu();
      const values = y.toArray();
      expect(values[0]).toBe(0.0);
      expect(values[1]).toBeCloseTo(0.0001, 5);
    });
  });
});
