import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: zero_grad', () => {
  describe('CPU Gradient Clearing', () => {
    it('should clear gradients on CPU tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z = y.sum();

      z.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should preserve CPU device through multiple cycles', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', requires_grad: true });

      // First cycle
      let y = x.mul(2);
      y.sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');

      x.zeroGrad();

      // Second cycle
      y = x.mul(3);
      y.sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
    });
  });

  describe('CPU Training Loop Simulation', () => {
    it('should work in CPU training loop', () => {
      const weights = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });

      for (let epoch = 0; epoch < 5; epoch++) {
        // Forward pass
        const output = weights.mul(2);
        const loss = output.sum();

        // Backward pass
        loss.backward();
        expect(weights.grad).not.toBe(null);
        expectDevice(weights.grad!, 'cpu');

        // Clear gradients
        weights.zeroGrad();
        expect(weights.grad).toBe(null);
      }

      // Weights should still be on CPU with requires_grad
      expectDevice(weights, 'cpu');
      expect(weights.requires_grad).toBe(true);
    });

    it('should handle complex CPU computation graph', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });

      // Forward pass with multiple operations
      const h1 = x.mul(2);
      const h2 = h1.relu();
      const h3 = h2.add(1);
      const loss = h3.mean();

      // Backward
      loss.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');

      // Clear
      x.zeroGrad();
      expect(x.grad).toBe(null);

      // Can do another forward/backward
      const output = x.mul(3).sum();
      output.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
    });
  });

  describe('CPU Shape Operations', () => {
    it('should work with 2D CPU tensors', () => {
      const x = torch.ones([3, 4], { device: 'cpu', requires_grad: true });
      x.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expect(x.grad!.shape).toEqual([3, 4]);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with reshaped CPU tensors', () => {
      const x = torch.ones([2, 3], { device: 'cpu', requires_grad: true });
      const y = x.reshape([6]);
      y.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });
});
