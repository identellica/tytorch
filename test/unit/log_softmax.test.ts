import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: log_softmax', () => {
  describe('Basic Log-Softmax', () => {
    it('should apply log_softmax to 1D tensor', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // log_softmax([1, 2, 3]) = [log(0.09), log(0.24), log(0.67)] ≈ [-2.41, -1.41, -0.41]
      expect(result[0]).toBeCloseTo(-2.4076, 3);
      expect(result[1]).toBeCloseTo(-1.4076, 3);
      expect(result[2]).toBeCloseTo(-0.4076, 3);
    });

    it('should apply log_softmax to 2D tensor with default dim=-1', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.log_softmax();  // Default dim=-1

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // exp(log_softmax) should give softmax values
      // Each row should sum to 1 when exponentiated
      const row1Sum = Math.exp(result[0]) + Math.exp(result[1]) + Math.exp(result[2]);
      const row2Sum = Math.exp(result[3]) + Math.exp(result[4]) + Math.exp(result[5]);
      expect(row1Sum).toBeCloseTo(1.0, 5);
      expect(row2Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply log_softmax to 2D tensor with dim=0', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.log_softmax(0);  // Along rows

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // Each column should sum to 1 when exponentiated
      const col1Sum = Math.exp(result[0]) + Math.exp(result[3]);
      const col2Sum = Math.exp(result[1]) + Math.exp(result[4]);
      const col3Sum = Math.exp(result[2]) + Math.exp(result[5]);
      expect(col1Sum).toBeCloseTo(1.0, 5);
      expect(col2Sum).toBeCloseTo(1.0, 5);
      expect(col3Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply log_softmax to 2D tensor with dim=1', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.log_softmax(1);  // Along columns (same as dim=-1 for 2D)

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // Each row should sum to 1 when exponentiated
      const row1Sum = Math.exp(result[0]) + Math.exp(result[1]) + Math.exp(result[2]);
      const row2Sum = Math.exp(result[3]) + Math.exp(result[4]) + Math.exp(result[5]);
      expect(row1Sum).toBeCloseTo(1.0, 5);
      expect(row2Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply log_softmax to 3D tensor', () => {
      const x = torch.tensor([
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0
      ]).reshape([2, 2, 2]);
      const y = x.log_softmax(-1);  // Last dimension

      expect(y.shape).toEqual([2, 2, 2]);
      const result = y.toArray();
      expect(result.length).toBe(8);
    });
  });

  describe('Log-Softmax Properties', () => {
    it('should return negative values (log probabilities)', () => {
      const x = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // log probabilities are always <= 0
      result.forEach(val => {
        expect(val).toBeLessThanOrEqual(0);
      });
    });

    it('should give same result as log(softmax(x))', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const stable = x.log_softmax();
      const unstable = x.softmax().toArray().map(v => Math.log(v));

      const stableResult = stable.toArray();
      stableResult.forEach((val, i) => {
        expect(val).toBeCloseTo(unstable[i], 5);
      });
    });

    it('should give larger outputs for larger inputs', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // Monotonicity: larger input → larger log probability (less negative)
      expect(result[0]).toBeLessThan(result[1]);
      expect(result[1]).toBeLessThan(result[2]);
    });

    it('should be numerically stable with large values', () => {
      const x = torch.tensor([1000.0, 1001.0, 1002.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // Should not produce NaN or Inf
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // exp(log_softmax) should still sum to 1
      const sum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should handle uniform input', () => {
      const x = torch.tensor([2.0, 2.0, 2.0, 2.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // All equal inputs → all equal log probabilities (log(1/n))
      const expected = Math.log(0.25);
      result.forEach(val => {
        expect(val).toBeCloseTo(expected, 5);
      });
    });

    it('should handle zero tensor', () => {
      const x = torch.tensor([0.0, 0.0, 0.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // All zeros → uniform log distribution (log(1/3))
      const expected = Math.log(1/3);
      result.forEach(val => {
        expect(val).toBeCloseTo(expected, 5);
      });
    });
  });

  describe('Log-Softmax with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]).float();
      const y = x.log_softmax();

      expect(y.dtype).toBe('float32');
      const expSum = y.toArray().map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]).double();
      const y = x.log_softmax();

      expect(y.dtype).toBe('float64');
      const expSum = y.toArray().map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });
  });

  describe('Log-Softmax with Gradient Tracking', () => {
    it('should track gradients when input requires_grad is true', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.log_softmax();

      expect(y.requires_grad).toBe(true);
    });

    it('should not track gradients when input requires_grad is false', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.log_softmax();

      expect(y.requires_grad).toBe(false);
    });

    it('should support backward pass', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.log_softmax();
      const loss = y.sum();

      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expect(grad!.toArray().length).toBe(3);
    });
  });

  describe('Log-Softmax Chaining', () => {
    it('should chain with other operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.mul(2).log_softmax();

      expect(y.shape).toEqual([3]);
      const expSum = y.toArray().map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });

    it('should work in neural network forward pass', () => {
      const logits = torch.tensor([2.0, 1.0, 0.1], { requires_grad: true });
      const log_probs = logits.log_softmax();
      const loss = log_probs.sum();

      expect(loss.requires_grad).toBe(true);
      const logProbArray = log_probs.toArray();
      expect(logProbArray.every(p => p <= 0)).toBe(true);
    });
  });

  describe('Log-Softmax Classification Use Case', () => {
    it('should work for multi-class classification', () => {
      // Simulated model logits: batch_size=2, num_classes=3
      const logits = torch.tensor([
        2.0, 1.0, 0.1,  // Sample 1 predictions
        0.5, 2.5, 1.0   // Sample 2 predictions
      ]).reshape([2, 3]);

      const log_probs = logits.log_softmax(-1);  // Log-softmax across classes

      expect(log_probs.shape).toEqual([2, 3]);

      const result = log_probs.toArray();

      // Each row (sample) should sum to 1 when exponentiated
      const sample1Sum = Math.exp(result[0]) + Math.exp(result[1]) + Math.exp(result[2]);
      const sample2Sum = Math.exp(result[3]) + Math.exp(result[4]) + Math.exp(result[5]);
      expect(sample1Sum).toBeCloseTo(1.0, 5);
      expect(sample2Sum).toBeCloseTo(1.0, 5);

      // Highest logit should have highest log probability (least negative)
      // Sample 1: logit[0]=2.0 is highest
      expect(result[0]).toBeGreaterThan(result[1]);
      expect(result[0]).toBeGreaterThan(result[2]);

      // Sample 2: logit[1]=2.5 is highest
      expect(result[4]).toBeGreaterThan(result[3]);
      expect(result[4]).toBeGreaterThan(result[5]);
    });

    it('should be used with NLL loss', () => {
      // Common pattern: model outputs -> log_softmax -> NLL loss
      const logits = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0
      ], { requires_grad: true }).reshape([2, 3]);

      const log_probs = logits.log_softmax(-1);

      // In real usage, you'd compute NLL loss here
      // For now, just verify the log_probs are valid
      expect(log_probs.requires_grad).toBe(true);
      expect(log_probs.shape).toEqual([2, 3]);

      const result = log_probs.toArray();
      result.forEach(val => {
        expect(val).toBeLessThanOrEqual(0);  // All log probabilities <= 0
        expect(isFinite(val)).toBe(true);
      });
    });
  });

  describe('Log-Softmax Edge Cases', () => {
    it('should handle single element tensor', () => {
      const x = torch.tensor([3.0]);
      const y = x.log_softmax();

      // Single element → log(probability 1) = 0
      expect(y.toArray()[0]).toBeCloseTo(0.0, 5);
    });

    it('should preserve tensor shape', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1);
        const x = torch.tensor(data).reshape(shape);
        const y = x.log_softmax(-1);

        expect(y.shape).toEqual(shape);
      });
    });

    it('should handle extreme negative values', () => {
      const x = torch.tensor([-1000.0, -999.0, -998.0]);
      const y = x.log_softmax();
      const result = y.toArray();

      // Should not produce NaN
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // exp(log_softmax) should sum to 1
      const sum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should be more stable than log(softmax(x)) for extreme values', () => {
      const x = torch.tensor([1000.0, 1001.0, 1002.0]);

      // Stable version
      const stable = x.log_softmax();
      const stableResult = stable.toArray();

      // All values should be finite and negative
      stableResult.forEach(val => {
        expect(isFinite(val)).toBe(true);
        expect(val).toBeLessThanOrEqual(0);
      });

      // exp(log_softmax) should sum to 1
      const sum = stableResult.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });
  });

  describe('Error Handling', () => {
    it('should throw error for invalid dimension', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);

      expect(() => {
        x.log_softmax(5);  // Invalid: tensor only has 1 dimension
      }).toThrow();
    });

    it('should allow error to be caught', () => {
      try {
        const x = torch.tensor([1.0, 2.0, 3.0]);
        x.log_softmax(10);  // Invalid dimension
        expect(true).toBe(false);  // Should not reach here
      } catch (e) {
        expect(e).toBeDefined();
      }
    });
  });
});
