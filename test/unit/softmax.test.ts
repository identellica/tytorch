import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: softmax', () => {
  describe('Basic Softmax', () => {
    it('should apply softmax to 1D tensor', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.softmax();
      const result = y.toArray();

      // softmax([1, 2, 3]) = [0.09, 0.24, 0.67] (approx)
      expect(result[0]).toBeCloseTo(0.09003, 4);
      expect(result[1]).toBeCloseTo(0.24473, 4);
      expect(result[2]).toBeCloseTo(0.66524, 4);
    });

    it('should apply softmax to 2D tensor with default dim=-1', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.softmax();  // Default dim=-1

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // Each row should sum to 1
      const row1Sum = result[0] + result[1] + result[2];
      const row2Sum = result[3] + result[4] + result[5];
      expect(row1Sum).toBeCloseTo(1.0, 5);
      expect(row2Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply softmax to 2D tensor with dim=0', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.softmax(0);  // Along rows

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // Each column should sum to 1
      const col1Sum = result[0] + result[3];
      const col2Sum = result[1] + result[4];
      const col3Sum = result[2] + result[5];
      expect(col1Sum).toBeCloseTo(1.0, 5);
      expect(col2Sum).toBeCloseTo(1.0, 5);
      expect(col3Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply softmax to 2D tensor with dim=1', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 3]);
      const y = x.softmax(1);  // Along columns (same as dim=-1 for 2D)

      expect(y.shape).toEqual([2, 3]);
      const result = y.toArray();

      // Each row should sum to 1
      const row1Sum = result[0] + result[1] + result[2];
      const row2Sum = result[3] + result[4] + result[5];
      expect(row1Sum).toBeCloseTo(1.0, 5);
      expect(row2Sum).toBeCloseTo(1.0, 5);
    });

    it('should apply softmax to 3D tensor', () => {
      const x = torch.tensor([
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0
      ]).reshape([2, 2, 2]);
      const y = x.softmax(-1);  // Last dimension

      expect(y.shape).toEqual([2, 2, 2]);
      const result = y.toArray();
      expect(result.length).toBe(8);
    });
  });

  describe('Softmax Properties', () => {
    it('should return values in range [0, 1]', () => {
      const x = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]);
      const y = x.softmax();
      const result = y.toArray();

      result.forEach(val => {
        expect(val).toBeGreaterThanOrEqual(0);
        expect(val).toBeLessThanOrEqual(1);
      });
    });

    it('should sum to 1 along specified dimension', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]);
      const y = x.softmax();
      const result = y.toArray();

      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    });

    it('should give larger outputs for larger inputs', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.softmax();
      const result = y.toArray();

      // Monotonicity: larger input → larger output
      expect(result[0]).toBeLessThan(result[1]);
      expect(result[1]).toBeLessThan(result[2]);
    });

    it('should be numerically stable with large values', () => {
      const x = torch.tensor([1000.0, 1001.0, 1002.0]);
      const y = x.softmax();
      const result = y.toArray();

      // Should not produce NaN or Inf
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // Should still sum to 1
      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should handle uniform input', () => {
      const x = torch.tensor([2.0, 2.0, 2.0, 2.0]);
      const y = x.softmax();
      const result = y.toArray();

      // All equal inputs → all equal outputs (1/n)
      result.forEach(val => {
        expect(val).toBeCloseTo(0.25, 5);
      });
    });

    it('should handle zero tensor', () => {
      const x = torch.tensor([0.0, 0.0, 0.0]);
      const y = x.softmax();
      const result = y.toArray();

      // All zeros → uniform distribution
      result.forEach(val => {
        expect(val).toBeCloseTo(1/3, 5);
      });
    });
  });

  describe('Softmax with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]).float();
      const y = x.softmax();

      expect(y.dtype).toBe('float32');
      const sum = y.toArray().reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]).double();
      const y = x.softmax();

      expect(y.dtype).toBe('float64');
      const sum = y.toArray().reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    });
  });

  describe('Softmax with Gradient Tracking', () => {
    it('should track gradients when input requires_grad is true', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.softmax();

      expect(y.requires_grad).toBe(true);
    });

    it('should not track gradients when input requires_grad is false', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.softmax();

      expect(y.requires_grad).toBe(false);
    });

    it('should support backward pass', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const y = x.softmax();
      const loss = y.sum();

      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expect(grad!.toArray().length).toBe(3);
    });
  });

  describe('Softmax Chaining', () => {
    it('should chain with other operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.mul(2).softmax();

      expect(y.shape).toEqual([3]);
      const sum = y.toArray().reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    });

    it('should work in neural network forward pass', () => {
      const logits = torch.tensor([2.0, 1.0, 0.1], { requires_grad: true });
      const probs = logits.softmax();
      const loss = probs.sum();

      expect(loss.requires_grad).toBe(true);
      const probArray = probs.toArray();
      expect(probArray.every(p => p >= 0 && p <= 1)).toBe(true);
    });
  });

  describe('Softmax Classification Use Case', () => {
    it('should work for multi-class classification', () => {
      // Simulated model logits: batch_size=2, num_classes=3
      const logits = torch.tensor([
        2.0, 1.0, 0.1,  // Sample 1 predictions
        0.5, 2.5, 1.0   // Sample 2 predictions
      ]).reshape([2, 3]);

      const probs = logits.softmax(-1);  // Softmax across classes

      expect(probs.shape).toEqual([2, 3]);

      const result = probs.toArray();

      // Each row (sample) should sum to 1
      const sample1Sum = result[0] + result[1] + result[2];
      const sample2Sum = result[3] + result[4] + result[5];
      expect(sample1Sum).toBeCloseTo(1.0, 5);
      expect(sample2Sum).toBeCloseTo(1.0, 5);

      // Highest logit should have highest probability
      // Sample 1: logit[0]=2.0 is highest
      expect(result[0]).toBeGreaterThan(result[1]);
      expect(result[0]).toBeGreaterThan(result[2]);

      // Sample 2: logit[1]=2.5 is highest
      expect(result[4]).toBeGreaterThan(result[3]);
      expect(result[4]).toBeGreaterThan(result[5]);
    });
  });

  describe('Softmax Edge Cases', () => {
    it('should handle single element tensor', () => {
      const x = torch.tensor([3.0]);
      const y = x.softmax();

      // Single element → probability 1
      expect(y.toArray()[0]).toBeCloseTo(1.0, 5);
    });

    it('should preserve tensor shape', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1);
        const x = torch.tensor(data).reshape(shape);
        const y = x.softmax(-1);

        expect(y.shape).toEqual(shape);
      });
    });

    it('should handle extreme negative values', () => {
      const x = torch.tensor([-1000.0, -999.0, -998.0]);
      const y = x.softmax();
      const result = y.toArray();

      // Should not produce NaN
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // Should sum to 1
      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });
  });

  describe('Error Handling', () => {
    it('should throw error for invalid dimension', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);

      expect(() => {
        x.softmax(5);  // Invalid: tensor only has 1 dimension
      }).toThrow();
    });

    it('should allow error to be caught', () => {
      try {
        const x = torch.tensor([1.0, 2.0, 3.0]);
        x.softmax(10);  // Invalid dimension
        expect(true).toBe(false);  // Should not reach here
      } catch (e) {
        expect(e).toBeDefined();
      }
    });
  });
});
