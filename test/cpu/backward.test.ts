import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: backward', () => {
  describe('CPU Backward Operations', () => {
    it('should compute gradients on CPU', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(x);
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      const gradValues = x.grad!.toArray();
      expect(gradValues[0]).toBeCloseTo(4.0, 5);
      expect(gradValues[1]).toBeCloseTo(6.0, 5);
    });

    it('should have gradient on same device as tensor', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x, 'cpu');
      expectDevice(x.grad!, 'cpu');
    });
  });

  describe('CPU Multi-tensor Gradients', () => {
    it('should compute gradients for multiple CPU tensors', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = torch.tensor([3.0, 4.0], { device: 'cpu', requires_grad: true });
      const z = x.add(y);
      const w = z.sum();

      w.backward();

      expect(x.grad).not.toBe(null);
      expect(y.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expectDevice(y.grad!, 'cpu');
    });
  });

  describe('CPU Backward with Different Dtypes', () => {
    it('should work with float32 on CPU', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', dtype: 'float32', requires_grad: true });
      const y = x.mul(x).sum();

      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expect(x.grad!.dtype).toBe('float32');
    });

    it('should work with float64 on CPU', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', dtype: 'float64', requires_grad: true });
      const y = x.mul(x).sum();

      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expect(x.grad!.dtype).toBe('float64');
    });
  });

  describe('CPU Complex Computation Graph', () => {
    it('should handle complex computation graph on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z = y.add(3);
      const w = z.mul(z);
      const loss = w.sum();

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');

      // Verify gradient values
      const gradValues = x.grad!.toArray();
      expect(gradValues).toHaveLength(2);
      // dloss/dx = dloss/dw * dw/dz * dz/dy * dy/dx
      // = 1 * 2*z * 1 * 2 = 4*z
      // z = 2*x + 3, so at x=[1,2]: z=[5,7]
      // gradients = 4*[5,7] = [20, 28]
      expect(gradValues[0]).toBeCloseTo(20.0, 5);
      expect(gradValues[1]).toBeCloseTo(28.0, 5);
    });
  });

  describe('CPU Backward Error Cases', () => {
    it('should throw error for CPU tensor without requires_grad', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu' });
      const y = x.sum();

      expect(() => {
        y.backward();
      }).toThrow();
    });
  });
});
