import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: zero_grad', () => {
  describe('Basic Gradient Clearing', () => {
    it('should clear gradient after backward', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.mul(2);
      const z = y.sum();

      z.backward();
      expect(x.grad).not.toBe(null);
      expect(x.grad!.toArray()).toEqual([2.0, 2.0, 2.0]);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with tensors that have no grad', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });

      // zeroGrad before any backward should be a no-op
      expect(() => x.zeroGrad()).not.toThrow();
      expect(x.grad).toBe(null);
    });

    it('should work when called multiple times', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.sum();

      y.backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);

      // Calling again should still be safe
      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });

  describe('Multiple Backward/ZeroGrad Cycles', () => {
    it('should allow multiple backward/zero_grad cycles', () => {
      const x = torch.tensor([2.0, 3.0], { requires_grad: true });

      // First cycle
      let y = x.mul(2);
      y.sum().backward();
      expect(x.grad!.toArray()).toEqual([2.0, 2.0]);

      x.zeroGrad();
      expect(x.grad).toBe(null);

      // Second cycle - new computation
      y = x.mul(3);
      y.sum().backward();
      expect(x.grad!.toArray()).toEqual([3.0, 3.0]);

      x.zeroGrad();
      expect(x.grad).toBe(null);

      // Third cycle
      y = x.mul(4);
      y.sum().backward();
      expect(x.grad!.toArray()).toEqual([4.0, 4.0]);
    });

    it('should simulate training loop pattern', () => {
      const weights = torch.tensor([0.5, -0.3, 0.8], { requires_grad: true });
      const learningRate = 0.01;

      for (let i = 0; i < 3; i++) {
        // Forward pass
        const output = weights.mul(2);
        const loss = output.sum();

        // Backward pass
        loss.backward();
        expect(weights.grad).not.toBe(null);

        // Simulate weight update (in real training, optimizer would do this)
        // weights = weights - lr * grad (we can't actually update, just checking grad exists)
        const gradSum = weights.grad!.toArray().reduce((a, b) => a + Math.abs(b), 0);
        expect(gradSum).toBeGreaterThan(0);

        // Clear gradients
        weights.zeroGrad();
        expect(weights.grad).toBe(null);
      }
    });
  });

  describe('Multi-Step Computation', () => {
    it('should work in multi-layer computation', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { requires_grad: true });
      const h1 = x.mul(2);      // [2, -4, 6]
      const h2 = h1.relu();     // [2, 0, 6]
      const h3 = h2.add(1);     // [3, 1, 7]
      const loss = h3.sum();    // 11

      loss.backward();
      expect(x.grad).not.toBe(null);
      expect(x.grad!.toArray()).toEqual([2.0, 0.0, 2.0]);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });

  describe('Requires Grad Property', () => {
    it('should not affect requires_grad property', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      expect(x.requires_grad).toBe(true);

      const y = x.sum();
      y.backward();

      x.zeroGrad();
      expect(x.requires_grad).toBe(true); // Should still be true
      expect(x.grad).toBe(null); // But grad should be cleared
    });
  });

  describe('Different Shapes', () => {
    it('should work with 1D tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { requires_grad: true });
      x.sum().backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with 2D tensors', () => {
      const x = torch.ones([2, 3], { requires_grad: true });
      x.sum().backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with 3D tensors', () => {
      const x = torch.ones([2, 2, 2], { requires_grad: true });
      x.sum().backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with scalar tensors', () => {
      const x = torch.tensor([5.0], { requires_grad: true });
      const y = x.mul(2);
      y.backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });

  describe('Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float32' });
      x.sum().backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float64' });
      x.sum().backward();
      expect(x.grad).not.toBe(null);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });
});
