import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: detach', () => {
  describe('Basic Detach', () => {
    it('should detach tensor from computation graph', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([2.0, 4.0, 6.0]);
    });

    it('should share storage with original tensor', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.detach();

      expect(y.toArray()).toEqual([1.0, 2.0]);
      expect(y.shape).toEqual([2]);
      expect(y.dtype).toBe(x.dtype);
    });

    it('should not affect original tensor requires_grad', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.detach();

      expect(x.requires_grad).toBe(true);
      expect(y.requires_grad).toBe(false);
    });
  });

  describe('Detach in Computation Graph', () => {
    it('should prevent gradient flow through detached tensor', () => {
      const x = torch.tensor([2.0, 3.0], { requires_grad: true });
      const y = x.mul(2);
      const z = y.detach(); // Detach here
      const w = z.mul(3);   // This won't track gradients from x

      // w.backward() would fail because w doesn't require grad
      expect(w.requires_grad).toBe(false);
    });

    it('should allow gradients before detach point', () => {
      const x = torch.tensor([2.0, 3.0], { requires_grad: true });
      const y = x.mul(2);   // [4, 6] - still in graph
      const z = y.detach(); // [4, 6] - detached

      // Compute loss using y (before detach)
      const loss = y.sum();
      loss.backward();

      expect(x.grad).not.toBe(null);
      expect(x.grad!.toArray()).toEqual([2.0, 2.0]);
    });

    it('should work with mixed computation', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.mul(2);        // [2, 4] - tracked
      const z = y.detach();      // [2, 4] - not tracked
      const w = y.add(1);        // [3, 5] - still tracked

      expect(z.requires_grad).toBe(false);
      expect(w.requires_grad).toBe(true);

      w.sum().backward();
      expect(x.grad).not.toBe(null);
      expect(x.grad!.toArray()).toEqual([2.0, 2.0]); // Gradient through y->w path
    });
  });

  describe('Detach with Different Shapes', () => {
    it('should work with 1D tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { requires_grad: true });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.shape).toEqual([4]);
      expect(y.toArray()).toEqual([1.0, 2.0, 3.0, 4.0]);
    });

    it('should work with 2D tensors', () => {
      const x = torch.ones([2, 3], { requires_grad: true }).mul(5);
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.shape).toEqual([2, 3]);
      expect(y.toArray()).toEqual([5.0, 5.0, 5.0, 5.0, 5.0, 5.0]);
    });

    it('should work with 3D tensors', () => {
      const x = torch.ones([2, 2, 2], { requires_grad: true });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.shape).toEqual([2, 2, 2]);
    });

    it('should work with scalar tensors', () => {
      const x = torch.tensor([5.0], { requires_grad: true });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.toArray()).toEqual([5.0]);
    });
  });

  describe('Detach with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float32' });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.dtype).toBe('float32');
      expect(y.toArray()).toEqual([1.0, 2.0]);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float64' });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.dtype).toBe('float64');
      expect(y.toArray()).toEqual([1.0, 2.0]);
    });
  });

  describe('Detach with Operations', () => {
    it('should work after arithmetic operations', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.add(1).mul(2).sub(1); // [(1+1)*2-1, (2+1)*2-1] = [3, 5]
      const z = y.detach();

      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([3.0, 5.0]);
    });

    it('should work after ReLU', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { requires_grad: true });
      const y = x.relu();
      const z = y.detach();

      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([0.0, 0.0, 1.0, 2.0]);
    });

    it('should work after shape operations', () => {
      const x = torch.ones([2, 3], { requires_grad: true });
      const y = x.reshape([6]);
      const z = y.detach();

      expect(z.requires_grad).toBe(false);
      expect(z.shape).toEqual([6]);
    });
  });

  describe('Detach Non-Gradient Tensors', () => {
    it('should work on tensors without requires_grad', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: false });
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.toArray()).toEqual([1.0, 2.0]);
    });

    it('should work on default tensors', () => {
      const x = torch.tensor([1.0, 2.0]);
      const y = x.detach();

      expect(y.requires_grad).toBe(false);
      expect(y.toArray()).toEqual([1.0, 2.0]);
    });
  });

  describe('Use Cases', () => {
    it('should be useful for inference on trained weights', () => {
      // Simulate trained weights
      const weights = torch.tensor([0.5, -0.3, 0.8], { requires_grad: true });

      // Detach for inference (no gradient tracking)
      const weightsForInference = weights.detach();
      const input = torch.tensor([1.0, 2.0, 3.0]);
      const output = weightsForInference.mul(input);

      expect(output.requires_grad).toBe(false);
    });

    it('should be useful for stopping gradient at certain point', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.mul(2);

      // Stop gradient here - anything after won't affect x's gradient
      const yDetached = y.detach();
      const z = yDetached.mul(3);

      expect(z.requires_grad).toBe(false);
    });
  });
});
