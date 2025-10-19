import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: zero_grad', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS zero_grad tests');
    }
  });

  describe('MPS Gradient Clearing', () => {
    it('should clear gradients on MPS tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.sum();

      z.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should preserve MPS device through multiple cycles', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });

      // First cycle
      let y = x.mul(2);
      y.sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      x.zeroGrad();

      // Second cycle
      y = x.mul(3);
      y.sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS Training Loop Simulation', () => {
    it('should work in MPS training loop', () => {
      const weights = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });

      for (let epoch = 0; epoch < 5; epoch++) {
        // Forward pass
        const output = weights.mul(2);
        const loss = output.sum();

        // Backward pass
        loss.backward();
        expect(weights.grad).not.toBe(null);
        expectDevice(weights.grad!, 'mps');

        // Clear gradients
        weights.zeroGrad();
        expect(weights.grad).toBe(null);
      }

      // Weights should still be on MPS with requires_grad
      expectDevice(weights, 'mps');
      expect(weights.requires_grad).toBe(true);
    });

    it('should handle complex MPS computation graph', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });

      // Forward pass with multiple operations
      const h1 = x.mul(2);
      const h2 = h1.relu();
      const h3 = h2.add(1);
      const loss = h3.mean();

      // Backward
      loss.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      // Clear
      x.zeroGrad();
      expect(x.grad).toBe(null);

      // Can do another forward/backward
      const output = x.mul(3).sum();
      output.backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS Shape Operations', () => {
    it('should work with 2D MPS tensors', () => {
      const x = torch.ones([3, 4], { device: 'mps', requires_grad: true });
      x.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expect(x.grad!.shape).toEqual([3, 4]);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with reshaped MPS tensors', () => {
      const x = torch.ones([2, 3], { device: 'mps', requires_grad: true });
      const y = x.reshape([6]);
      y.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });

  describe('MPS Device Transfer', () => {
    it('should work with tensor created directly on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should work with gradients transferred to CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      y.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      // Transfer grad to CPU to inspect
      const grad_cpu = x.grad!.cpu();
      expectDevice(grad_cpu, 'cpu');
      expect(grad_cpu.toArray()).toEqual([2.0, 2.0, 2.0]);

      // Clear on MPS
      x.zeroGrad();
      expect(x.grad).toBe(null);
    });

    it('should maintain MPS device after clearing and recomputing', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      // First computation
      x.sum().backward();
      expectDevice(x.grad!, 'mps');

      x.zeroGrad();

      // Second computation - should still be MPS
      x.mul(3).sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS with ReLU', () => {
    it('should work with ReLU activation on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.relu();
      y.sum().backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expect(x.grad!.toArray()).toEqual([1.0, 0.0, 1.0]);

      x.zeroGrad();
      expect(x.grad).toBe(null);
    });
  });
});
