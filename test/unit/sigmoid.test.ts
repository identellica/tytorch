import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: sigmoid', () => {
  describe('Basic Sigmoid', () => {
    it('should apply sigmoid to scalar', () => {
      const x = torch.tensor([0.0]);
      const y = x.sigmoid();
      expect(y.toArray()[0]).toBeCloseTo(0.5);
    });

    it('should apply sigmoid to 1D tensor', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]);
      const y = x.sigmoid();
      const result = y.toArray();

      // σ(x) = 1 / (1 + exp(-x))
      expect(result[0]).toBeCloseTo(0.119202922, 5);  // σ(-2)
      expect(result[1]).toBeCloseTo(0.268941421, 5);  // σ(-1)
      expect(result[2]).toBeCloseTo(0.5, 5);          // σ(0)
      expect(result[3]).toBeCloseTo(0.731058579, 5);  // σ(1)
      expect(result[4]).toBeCloseTo(0.880797078, 5);  // σ(2)
    });

    it('should apply sigmoid to 2D tensor', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0]).reshape([2, 2]);
      const y = x.sigmoid();

      expect(y.shape).toEqual([2, 2]);
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.268941421, 5);
      expect(result[1]).toBeCloseTo(0.5, 5);
      expect(result[2]).toBeCloseTo(0.731058579, 5);
      expect(result[3]).toBeCloseTo(0.880797078, 5);
    });

    it('should apply sigmoid to 3D tensor', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 2, 2]);
      const y = x.sigmoid();

      expect(y.shape).toEqual([2, 2, 2]);
      expect(y.toArray().length).toBe(8);
    });
  });

  describe('Sigmoid Properties', () => {
    it('should return values in range (0, 1)', () => {
      const x = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]);
      const y = x.sigmoid();
      const result = y.toArray();

      result.forEach(val => {
        expect(val).toBeGreaterThan(0);
        expect(val).toBeLessThan(1);
      });
    });

    it('should be symmetric around 0.5', () => {
      const x = torch.tensor([2.0]);
      const y = torch.tensor([-2.0]);

      const sigmoid_x = x.sigmoid().toArray()[0];
      const sigmoid_neg_x = y.sigmoid().toArray()[0];

      // σ(x) + σ(-x) = 1
      expect(sigmoid_x + sigmoid_neg_x).toBeCloseTo(1.0, 5);
    });

    it('should approach 0 for large negative values', () => {
      const x = torch.tensor([-10.0, -20.0]);
      const y = x.sigmoid();
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(0.0, 4);
      expect(result[1]).toBeCloseTo(0.0, 4);
    });

    it('should approach 1 for large positive values', () => {
      const x = torch.tensor([10.0, 20.0]);
      const y = x.sigmoid();
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(1.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });
  });

  describe('Sigmoid with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0]).float();
      const y = x.sigmoid();

      expect(y.dtype).toBe('float32');
      expect(y.toArray()[0]).toBeCloseTo(0.731058579, 5);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0]).double();
      const y = x.sigmoid();

      expect(y.dtype).toBe('float64');
      expect(y.toArray()[0]).toBeCloseTo(0.731058579, 5);
    });

    it('should work with int converted to float', () => {
      const x = torch.tensor([1.0, 2.0]).int().float();
      const y = x.sigmoid();

      expect(y.dtype).toBe('float32');
      expect(y.toArray()[0]).toBeCloseTo(0.731058579, 5);
    });
  });

  describe('Sigmoid with Gradient Tracking', () => {
    it('should track gradients when input requires_grad is true', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.sigmoid();

      expect(y.requires_grad).toBe(true);
    });

    it('should not track gradients when input requires_grad is false', () => {
      const x = torch.tensor([1.0, 2.0]);
      const y = x.sigmoid();

      expect(y.requires_grad).toBe(false);
    });

    it('should support backward pass', () => {
      const x = torch.tensor([1.0], { requires_grad: true });
      const y = x.sigmoid();

      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();

      // Gradient of sigmoid: σ(x) * (1 - σ(x))
      const sigmoid_val = 0.731058579;
      const expected_grad = sigmoid_val * (1 - sigmoid_val);
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });
  });

  describe('Sigmoid Chaining', () => {
    it('should chain with other operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.mul(2).sigmoid().add(0.5);

      expect(y.shape).toEqual([3]);
      const result = y.toArray();
      result.forEach(val => {
        expect(val).toBeGreaterThan(0.5);
        expect(val).toBeLessThan(1.5);
      });
    });

    it('should work in neural network forward pass', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { requires_grad: true });

      const h = x.mul(w1).sigmoid();
      const output = h.sum();

      expect(output.requires_grad).toBe(true);
      expect(h.toArray().length).toBe(3);
    });

    it('should compose with relu', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]);
      const y = x.relu().sigmoid();

      // relu zeros out negatives, then sigmoid applied
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.5, 5); // sigmoid(0)
      expect(result[1]).toBeCloseTo(0.5, 5); // sigmoid(0)
      expect(result[2]).toBeCloseTo(0.5, 5); // sigmoid(0)
      expect(result[3]).toBeCloseTo(0.731058579, 5); // sigmoid(1)
      expect(result[4]).toBeCloseTo(0.880797078, 5); // sigmoid(2)
    });
  });

  describe('Sigmoid Edge Cases', () => {
    it('should handle zero tensor', () => {
      const x = torch.tensor([0.0, 0.0, 0.0]);
      const y = x.sigmoid();

      y.toArray().forEach(val => {
        expect(val).toBeCloseTo(0.5, 5);
      });
    });

    it('should handle single element tensor', () => {
      const x = torch.tensor([3.0]);
      const y = x.sigmoid();

      expect(y.toArray()[0]).toBeCloseTo(0.952574127, 5);
    });

    it('should preserve tensor shape', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1);
        const x = torch.tensor(data).reshape(shape);
        const y = x.sigmoid();

        expect(y.shape).toEqual(shape);
      });
    });
  });
});
