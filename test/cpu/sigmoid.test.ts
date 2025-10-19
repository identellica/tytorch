import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('CPU: sigmoid', () => {
  describe('CPU Sigmoid Basic', () => {
    it('should apply sigmoid on CPU', () => {
      const x = torch.tensor([0.0], { device: 'cpu' });
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      expect(y.toArray()[0]).toBeCloseTo(0.5);
    });

    it('should apply sigmoid to 1D tensor on CPU', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'cpu' });
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.119202922, 5);
      expect(result[2]).toBeCloseTo(0.5, 5);
      expect(result[4]).toBeCloseTo(0.880797078, 5);
    });

    it('should apply sigmoid to 2D tensor on CPU', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { device: 'cpu' }).reshape([2, 2]);
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 2]);
      expect(y.toArray()[1]).toBeCloseTo(0.5, 5);
    });
  });

  describe('CPU Sigmoid with Gradient', () => {
    it('should track gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on CPU', () => {
      const x = torch.tensor([1.0], { device: 'cpu', requires_grad: true });
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'cpu');

      const sigmoid_val = 0.731058579;
      const expected_grad = sigmoid_val * (1 - sigmoid_val);
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });
  });

  describe('CPU Sigmoid Chaining', () => {
    it('should chain sigmoid with other CPU operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.mul(2).sigmoid().add(0.5);

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([3]);
    });

    it('should work in neural network forward pass on CPU', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { device: 'cpu', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });

      const h = x.mul(w1).sigmoid();
      const output = h.sum();

      expectDevice(output, 'cpu');
      expect(output.requires_grad).toBe(true);
    });

    it('should compose sigmoid with relu on CPU', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'cpu' });
      const y = x.relu().sigmoid();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.5, 5); // sigmoid(relu(-2)) = sigmoid(0)
      expect(result[4]).toBeCloseTo(0.880797078, 5); // sigmoid(relu(2)) = sigmoid(2)
    });
  });

  describe('CPU Sigmoid Complex Computation', () => {
    it('should work with multi-layer sigmoid network on CPU', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });
      const w2 = torch.tensor([0.2, 0.4, -0.1], { device: 'cpu', requires_grad: true });

      const h1 = x.mul(w1).sigmoid();
      const h2 = h1.mul(w2).sigmoid();
      const output = h2.sum();

      expectDevice(output, 'cpu');
      expect(output.requires_grad).toBe(true);
      expect(h1.toArray().length).toBe(3);
      expect(h2.toArray().length).toBe(3);
    });

    it('should handle binary classification on CPU', () => {
      // Simulate binary classification logits
      const logits = torch.tensor([-0.5, 2.0, -1.0, 3.0], { device: 'cpu' });
      const probs = logits.sigmoid();

      expectDevice(probs, 'cpu');

      // All probabilities should be in (0, 1)
      probs.toArray().forEach(p => {
        expect(p).toBeGreaterThan(0);
        expect(p).toBeLessThan(1);
      });
    });

    it('should work with batch processing on CPU', () => {
      // Batch of 4 samples, each with 3 features
      const batch = torch.tensor([
        1.0, -1.0, 2.0,
        -2.0, 0.0, 1.5,
        0.5, -0.5, 0.0,
        3.0, -3.0, 1.0
      ], { device: 'cpu' }).reshape([4, 3]);

      const output = batch.sigmoid();

      expectDevice(output, 'cpu');
      expect(output.shape).toEqual([4, 3]);
      expect(output.toArray().length).toBe(12);

      // Check all values are in valid range
      output.toArray().forEach(val => {
        expect(val).toBeGreaterThan(0);
        expect(val).toBeLessThan(1);
      });
    });
  });

  describe('CPU Sigmoid Edge Cases', () => {
    it('should handle extreme values on CPU', () => {
      const x = torch.tensor([-100.0, 100.0], { device: 'cpu' });
      const y = x.sigmoid();

      expectDevice(y, 'cpu');
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(0.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });

    it('should preserve CPU device through operations', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu' });
      const y = x.sigmoid().mul(2).sigmoid();

      expectDevice(y, 'cpu');
    });
  });
});
