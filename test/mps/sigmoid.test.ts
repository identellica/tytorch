import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('MPS: sigmoid', () => {
  describe('MPS Sigmoid Basic', () => {
    it('should apply sigmoid on MPS', () => {
      const x = torch.tensor([0.0], { device: 'mps' });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      expect(y.toArray()[0]).toBeCloseTo(0.5);
    });

    it('should apply sigmoid to 1D tensor on MPS', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.119202922, 5);
      expect(result[2]).toBeCloseTo(0.5, 5);
      expect(result[4]).toBeCloseTo(0.880797078, 5);
    });

    it('should apply sigmoid to 2D tensor on MPS', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { device: 'mps' }).reshape([2, 2]);
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2]);
      expect(y.toArray()[1]).toBeCloseTo(0.5, 5);
    });

    it('should apply sigmoid to 3D tensor on MPS', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], { device: 'mps' }).reshape([2, 2, 2]);
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2, 2]);
      expect(y.toArray().length).toBe(8);
    });
  });

  describe('MPS Sigmoid with Gradient', () => {
    it('should track gradients on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on MPS', () => {
      const x = torch.tensor([1.0], { device: 'mps', requires_grad: true });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');

      const sigmoid_val = 0.731058579;
      const expected_grad = sigmoid_val * (1 - sigmoid_val);
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });

    it('should compute gradients for multi-element tensor on MPS', () => {
      const x = torch.tensor([0.0, 1.0, -1.0], { device: 'mps', requires_grad: true });
      const y = x.sigmoid();
      const loss = y.sum();

      expectDevice(loss, 'mps');
      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');

      // Each gradient should be σ(x) * (1 - σ(x))
      const grad_arr = grad!.toArray();
      expect(grad_arr.length).toBe(3);
      grad_arr.forEach(g => {
        expect(g).toBeGreaterThan(0);
        expect(g).toBeLessThanOrEqual(0.25); // Max at x=0
      });
    });
  });

  describe('MPS Sigmoid Chaining', () => {
    it('should chain sigmoid with other MPS operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.mul(2).sigmoid().add(0.5);

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([3]);
    });

    it('should work in neural network forward pass on MPS', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { device: 'mps', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });

      const h = x.mul(w1).sigmoid();
      const output = h.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);
    });

    it('should compose sigmoid with relu on MPS', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.relu().sigmoid();

      expectDevice(y, 'mps');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.5, 5); // sigmoid(relu(-2)) = sigmoid(0)
      expect(result[4]).toBeCloseTo(0.880797078, 5); // sigmoid(relu(2)) = sigmoid(2)
    });

    it('should chain multiple sigmoid operations on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.sigmoid().sigmoid(); // Double sigmoid

      expectDevice(y, 'mps');
      // Double sigmoid should still be in (0, 1) and closer to 0.5
      y.toArray().forEach(val => {
        expect(val).toBeGreaterThan(0.5);
        expect(val).toBeLessThan(0.75);
      });
    });
  });

  describe('MPS Sigmoid Complex Computation', () => {
    it('should work with multi-layer sigmoid network on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });
      const w2 = torch.tensor([0.2, 0.4, -0.1], { device: 'mps', requires_grad: true });

      const h1 = x.mul(w1).sigmoid();
      const h2 = h1.mul(w2).sigmoid();
      const output = h2.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);
      expect(h1.toArray().length).toBe(3);
      expect(h2.toArray().length).toBe(3);
    });

    it('should handle binary classification on MPS', () => {
      // Simulate binary classification logits
      const logits = torch.tensor([-0.5, 2.0, -1.0, 3.0], { device: 'mps' });
      const probs = logits.sigmoid();

      expectDevice(probs, 'mps');

      // All probabilities should be in (0, 1)
      probs.toArray().forEach(p => {
        expect(p).toBeGreaterThan(0);
        expect(p).toBeLessThan(1);
      });

      // Higher logits should give higher probabilities
      const prob_arr = probs.toArray();
      expect(prob_arr[1]).toBeGreaterThan(prob_arr[0]); // 2.0 > -0.5
      expect(prob_arr[3]).toBeGreaterThan(prob_arr[1]); // 3.0 > 2.0
    });

    it('should work with batch processing on MPS', () => {
      // Batch of 4 samples, each with 3 features
      const batch = torch.tensor([
        1.0, -1.0, 2.0,
        -2.0, 0.0, 1.5,
        0.5, -0.5, 0.0,
        3.0, -3.0, 1.0
      ], { device: 'mps' }).reshape([4, 3]);

      const output = batch.sigmoid();

      expectDevice(output, 'mps');
      expect(output.shape).toEqual([4, 3]);
      expect(output.toArray().length).toBe(12);

      // Check all values are in valid range
      output.toArray().forEach(val => {
        expect(val).toBeGreaterThan(0);
        expect(val).toBeLessThan(1);
      });
    });

    it('should work with full neural network on MPS', () => {
      // Input layer: 4 features
      const x = torch.tensor([0.5, -0.3, 0.8, -0.2], { device: 'mps', requires_grad: true });

      // Hidden layer 1: 4 -> 3
      const w1 = torch.tensor([
        0.1, 0.2, -0.1,
        -0.2, 0.3, 0.1,
        0.15, -0.1, 0.2,
        0.05, 0.1, -0.15
      ], { device: 'mps', requires_grad: true }).reshape([4, 3]);

      const h1 = x.reshape([1, 4]).matmul(w1).sigmoid();

      // Hidden layer 2: 3 -> 2
      const w2 = torch.tensor([
        0.2, -0.1,
        -0.15, 0.25,
        0.1, 0.05
      ], { device: 'mps', requires_grad: true }).reshape([3, 2]);

      const h2 = h1.matmul(w2).sigmoid();

      // Output
      const output = h2.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);

      // Backward pass should work
      output.backward();
      expect(x.grad).toBeDefined();
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS Sigmoid Edge Cases', () => {
    it('should handle extreme values on MPS', () => {
      const x = torch.tensor([-100.0, 100.0], { device: 'mps' });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(0.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });

    it('should preserve MPS device through operations', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps' });
      const y = x.sigmoid().mul(2).sigmoid();

      expectDevice(y, 'mps');
    });

    it('should handle zero tensor on MPS', () => {
      const x = torch.tensor([0.0, 0.0, 0.0], { device: 'mps' });
      const y = x.sigmoid();

      expectDevice(y, 'mps');
      y.toArray().forEach(val => {
        expect(val).toBeCloseTo(0.5, 5);
      });
    });

    it('should work with different tensor shapes on MPS', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1 - 1.0);
        const x = torch.tensor(data, { device: 'mps' }).reshape(shape);
        const y = x.sigmoid();

        expectDevice(y, 'mps');
        expect(y.shape).toEqual(shape);
      });
    });
  });

  describe('MPS Sigmoid Properties', () => {
    it('should maintain sigmoid symmetry on MPS', () => {
      const x = torch.tensor([2.0], { device: 'mps' });
      const y = torch.tensor([-2.0], { device: 'mps' });

      const sigmoid_x = x.sigmoid().toArray()[0];
      const sigmoid_neg_x = y.sigmoid().toArray()[0];

      // σ(x) + σ(-x) = 1
      expect(sigmoid_x + sigmoid_neg_x).toBeCloseTo(1.0, 5);
    });

    it('should have maximum gradient at zero on MPS', () => {
      const x = torch.tensor([0.0], { device: 'mps', requires_grad: true });
      const y = x.sigmoid();

      y.backward();

      const grad = x.grad!.toArray()[0];
      // Gradient at x=0 is σ(0) * (1 - σ(0)) = 0.5 * 0.5 = 0.25
      expect(grad).toBeCloseTo(0.25, 5);
    });
  });
});
