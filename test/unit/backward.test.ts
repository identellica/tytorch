import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: backward', () => {
  describe('Basic Backward', () => {
    it('should compute gradients for simple scalar backward', () => {
      const x = torch.tensor([2.0, 3.0], { requires_grad: true });
      const y = x.mul(x);  // y = [4, 9]
      const z = y.sum();   // z = 13 (scalar)

      z.backward();

      expect(x.grad).not.toBe(null);
      const gradValues = x.grad!.toArray();
      expect(gradValues).toHaveLength(2);
      expect(gradValues[0]).toBeCloseTo(4.0, 5);  // dz/dx = 2*x = 2*2 = 4
      expect(gradValues[1]).toBeCloseTo(6.0, 5);  // dz/dx = 2*x = 2*3 = 6
    });

    it('should have null grad before calling backward', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      expect(x.grad).toBe(null);
    });

    it('should compute gradients for sum operation', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.sum();

      y.backward();

      expect(x.grad).not.toBe(null);
      const gradValues = x.grad!.toArray();
      expect(gradValues).toEqual([1.0, 1.0, 1.0]);  // dy/dx = 1 for all elements
    });

    it('should compute gradients for multi-step computation', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.mul(2);     // y = [2, 4, 6]
      const z = y.add(3);     // z = [5, 7, 9]
      const w = z.sum();      // w = 21 (scalar)

      w.backward();

      expect(x.grad).not.toBe(null);
      const gradValues = x.grad!.toArray();
      expect(gradValues).toEqual([2.0, 2.0, 2.0]);  // dw/dx = 2 (constant)
    });
  });

  describe('Non-scalar Backward', () => {
    it('should support backward with gradient argument', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.mul(x);  // y = [1, 4] (non-scalar)

      const gradient = torch.tensor([1.0, 1.0]);
      y.backward(gradient);

      expect(x.grad).not.toBe(null);
      const gradValues = x.grad!.toArray();
      expect(gradValues[0]).toBeCloseTo(2.0, 5);  // dy/dx * gradient = 2*1*1 = 2
      expect(gradValues[1]).toBeCloseTo(4.0, 5);  // dy/dx * gradient = 2*2*1 = 4
    });
  });

  describe('Error Handling', () => {
    it('should throw error when calling backward on tensor without requires_grad', () => {
      const x = torch.tensor([1.0, 2.0]);  // requires_grad = false
      const y = x.sum();

      expect(() => {
        y.backward();
      }).toThrow();
    });
  });

  describe('Gradient Propagation', () => {
    it('should propagate gradients through multiple tensors', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = torch.tensor([3.0, 4.0], { requires_grad: true });
      const z = x.mul(y);  // z = [3, 8]
      const w = z.sum();   // w = 11

      w.backward();

      expect(x.grad).not.toBe(null);
      expect(y.grad).not.toBe(null);

      const xGradValues = x.grad!.toArray();
      const yGradValues = y.grad!.toArray();

      expect(xGradValues).toEqual([3.0, 4.0]);  // dw/dx = y
      expect(yGradValues).toEqual([1.0, 2.0]);  // dw/dy = x
    });
  });

  describe('Gradient Properties', () => {
    it('should return gradient tensor with correct shape', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expect(x.grad!.shape).toEqual([3]);
    });

    it('should return gradient tensor with correct dtype', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float32' });
      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expect(x.grad!.dtype).toBe('float32');
    });
  });

  describe('Chain Rule', () => {
    it('should correctly apply chain rule', () => {
      const x = torch.tensor([2.0], { requires_grad: true });
      const y = x.mul(x);    // y = x^2 = 4
      const z = y.mul(y);    // z = y^2 = 16
      const w = z.sum();     // w = 16

      w.backward();

      expect(x.grad).not.toBe(null);
      // dw/dx = dw/dz * dz/dy * dy/dx = 1 * 2*y * 2*x = 1 * 2*4 * 2*2 = 1 * 8 * 4 = 32
      const gradValue = x.grad!.toArray()[0];
      expect(gradValue).toBeCloseTo(32.0, 5);
    });
  });
});
