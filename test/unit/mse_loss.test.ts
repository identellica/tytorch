import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: mse_loss', () => {
  describe('Basic MSE Loss', () => {
    it('should compute MSE loss with mean reduction', () => {
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0]);
      const targets = torch.tensor([3.0, -0.5, 2.0, 7.0]);
      const loss = predictions.mse_loss(targets);

      // MSE = mean([(2.5-3)^2, (0-(-0.5))^2, (2-2)^2, (8-7)^2])
      //     = mean([0.25, 0.25, 0, 1])
      //     = 1.5 / 4 = 0.375
      expect(loss.toArray()[0]).toBeCloseTo(0.375, 5);
    });

    it('should compute MSE loss with sum reduction', () => {
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0]);
      const targets = torch.tensor([3.0, -0.5, 2.0, 7.0]);
      const loss = predictions.mse_loss(targets, "sum");

      // Sum = 0.25 + 0.25 + 0 + 1 = 1.5
      expect(loss.toArray()[0]).toBeCloseTo(1.5, 5);
    });

    it('should compute MSE loss with none reduction', () => {
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0]);
      const targets = torch.tensor([3.0, -0.5, 2.0, 7.0]);
      const loss = predictions.mse_loss(targets, "none");

      expect(loss.shape).toEqual([4]);
      const result = loss.toArray();
      expect(result[0]).toBeCloseTo(0.25, 5);   // (2.5-3)^2
      expect(result[1]).toBeCloseTo(0.25, 5);   // (0-(-0.5))^2
      expect(result[2]).toBeCloseTo(0.0, 5);    // (2-2)^2
      expect(result[3]).toBeCloseTo(1.0, 5);    // (8-7)^2
    });

    it('should handle perfect predictions (zero loss)', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0]);
      const targets = torch.tensor([1.0, 2.0, 3.0]);
      const loss = predictions.mse_loss(targets);

      expect(loss.toArray()[0]).toBeCloseTo(0.0, 5);
    });

    it('should work with 2D tensors', () => {
      const predictions = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0
      ]).reshape([2, 3]);
      const targets = torch.tensor([
        1.5, 2.5, 3.5,
        4.5, 5.5, 6.5
      ]).reshape([2, 3]);

      const loss = predictions.mse_loss(targets);

      // All errors are 0.5, so squared = 0.25, mean = 0.25
      expect(loss.toArray()[0]).toBeCloseTo(0.25, 5);
    });
  });

  describe('MSE Loss Properties', () => {
    it('should always return non-negative values', () => {
      const predictions = torch.tensor([1.0, -5.0, 10.0]);
      const targets = torch.tensor([2.0, -3.0, 8.0]);
      const loss = predictions.mse_loss(targets);

      expect(loss.toArray()[0]).toBeGreaterThanOrEqual(0);
    });

    it('should be symmetric in squared differences', () => {
      const a = torch.tensor([1.0, 2.0, 3.0]);
      const b = torch.tensor([4.0, 5.0, 6.0]);

      const loss1 = a.mse_loss(b);
      const loss2 = b.mse_loss(a);

      expect(loss1.toArray()[0]).toBeCloseTo(loss2.toArray()[0], 5);
    });

    it('should handle negative values correctly', () => {
      const predictions = torch.tensor([-1.0, -2.0, -3.0]);
      const targets = torch.tensor([-1.5, -2.5, -3.5]);
      const loss = predictions.mse_loss(targets);

      // All squared differences are 0.25, mean = 0.25
      expect(loss.toArray()[0]).toBeCloseTo(0.25, 5);
    });

    it('should scale quadratically with error magnitude', () => {
      const predictions1 = torch.tensor([1.0, 1.0]);
      const targets = torch.tensor([0.0, 0.0]);
      const loss1 = predictions1.mse_loss(targets);

      const predictions2 = torch.tensor([2.0, 2.0]);
      const loss2 = predictions2.mse_loss(targets);

      // Doubling error should quadruple loss
      expect(loss2.toArray()[0]).toBeCloseTo(4 * loss1.toArray()[0], 5);
    });
  });

  describe('MSE Loss with Different Dtypes', () => {
    it('should work with float32', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0]).float();
      const targets = torch.tensor([1.5, 2.5, 3.5]).float();
      const loss = predictions.mse_loss(targets);

      expect(loss.dtype).toBe('float32');
      expect(loss.toArray()[0]).toBeCloseTo(0.25, 5);
    });

    it('should work with float64', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0]).double();
      const targets = torch.tensor([1.5, 2.5, 3.5]).double();
      const loss = predictions.mse_loss(targets);

      expect(loss.dtype).toBe('float64');
      expect(loss.toArray()[0]).toBeCloseTo(0.25, 5);
    });
  });

  describe('MSE Loss with Gradient Tracking', () => {
    it('should track gradients when input requires_grad is true', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5]);
      const loss = predictions.mse_loss(targets);

      expect(loss.requires_grad).toBe(true);
    });

    it('should support backward pass', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5]);
      const loss = predictions.mse_loss(targets);

      loss.backward();

      const grad = predictions.grad;
      expect(grad).toBeDefined();
      expect(grad!.toArray().length).toBe(3);
    });

    it('should work in training loop pattern', () => {
      const predictions = torch.tensor([2.0, 4.0, 6.0], { requires_grad: true });
      const targets = torch.tensor([1.0, 3.0, 5.0]);

      const loss = predictions.mse_loss(targets);

      expect(loss.requires_grad).toBe(true);
      expect(loss.toArray()[0]).toBeGreaterThan(0);
    });
  });

  describe('MSE Loss Regression Use Case', () => {
    it('should work for simple linear regression', () => {
      // Model predictions vs actual values
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0]);
      const actual = torch.tensor([3.0, -0.5, 2.0, 7.0]);

      const loss = predictions.mse_loss(actual);

      // Average squared error
      expect(loss.toArray()[0]).toBeCloseTo(0.375, 5);
    });

    it('should work for batch regression', () => {
      // Batch of 3 samples, 4 features each
      const predictions = torch.tensor([
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10.0, 11.0, 12.0
      ]).reshape([3, 4]);

      const targets = torch.tensor([
        1.1, 2.1, 3.1, 4.1,
        5.1, 6.1, 7.1, 8.1,
        9.1, 10.1, 11.1, 12.1
      ]).reshape([3, 4]);

      const loss = predictions.mse_loss(targets);

      // All errors are 0.1, so squared = 0.01, mean = 0.01
      expect(loss.toArray()[0]).toBeCloseTo(0.01, 5);
    });

    it('should work with per-sample losses', () => {
      // Sometimes we want loss per sample, not averaged
      const predictions = torch.tensor([
        1.0, 2.0,
        3.0, 4.0
      ]).reshape([2, 2]);

      const targets = torch.tensor([
        2.0, 3.0,
        4.0, 5.0
      ]).reshape([2, 2]);

      const losses = predictions.mse_loss(targets, "none");

      expect(losses.shape).toEqual([2, 2]);
      const result = losses.toArray();
      // Each error is 1.0, so squared = 1.0
      expect(result.every(val => Math.abs(val - 1.0) < 0.001)).toBe(true);
    });
  });

  describe('MSE Loss Edge Cases', () => {
    it('should handle single element tensors', () => {
      const predictions = torch.tensor([5.0]);
      const targets = torch.tensor([3.0]);
      const loss = predictions.mse_loss(targets);

      // (5-3)^2 = 4
      expect(loss.toArray()[0]).toBeCloseTo(4.0, 5);
    });

    it('should handle large values', () => {
      const predictions = torch.tensor([1000.0, 2000.0]);
      const targets = torch.tensor([1001.0, 2001.0]);
      const loss = predictions.mse_loss(targets);

      // Mean of [1, 1] = 1
      expect(loss.toArray()[0]).toBeCloseTo(1.0, 5);
    });

    it('should preserve tensor shape with none reduction', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data1 = Array.from({ length: size }, (_, i) => i * 0.1);
        const data2 = Array.from({ length: size }, (_, i) => i * 0.1 + 0.1);

        const predictions = torch.tensor(data1).reshape(shape);
        const targets = torch.tensor(data2).reshape(shape);
        const loss = predictions.mse_loss(targets, "none");

        expect(loss.shape).toEqual(shape);
      });
    });

    it('should return scalar with mean reduction', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape([2, 2]);
      const targets = torch.tensor([1.5, 2.5, 3.5, 4.5]).reshape([2, 2]);
      const loss = predictions.mse_loss(targets, "mean");

      expect(loss.shape).toEqual([]);  // Scalar
      expect(loss.toArray().length).toBe(1);
    });

    it('should return scalar with sum reduction', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape([2, 2]);
      const targets = torch.tensor([1.5, 2.5, 3.5, 4.5]).reshape([2, 2]);
      const loss = predictions.mse_loss(targets, "sum");

      expect(loss.shape).toEqual([]);  // Scalar
      expect(loss.toArray().length).toBe(1);
    });
  });

  describe('Error Handling', () => {
    it('should throw error for missing target', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0]);

      expect(() => {
        // @ts-expect-error - Testing error handling
        predictions.mse_loss();
      }).toThrow();
    });

    it('should allow error to be caught', () => {
      try {
        const predictions = torch.tensor([1.0, 2.0, 3.0]);
        // @ts-expect-error - Testing error handling
        predictions.mse_loss();
        expect(true).toBe(false);  // Should not reach here
      } catch (e) {
        expect(e).toBeDefined();
      }
    });
  });
});
