import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: tanh', () => {
  describe('Basic Tanh', () => {
    it('should apply tanh to scalar', () => {
      const x = torch.tensor([0.0]);
      const y = x.tanh();
      expect(y.toArray()[0]).toBeCloseTo(0.0);
    });

    it('should apply tanh to 1D tensor', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]);
      const y = x.tanh();
      const result = y.toArray();

      // tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
      expect(result[0]).toBeCloseTo(-0.964027581, 5);  // tanh(-2)
      expect(result[1]).toBeCloseTo(-0.761594156, 5);  // tanh(-1)
      expect(result[2]).toBeCloseTo(0.0, 5);            // tanh(0)
      expect(result[3]).toBeCloseTo(0.761594156, 5);   // tanh(1)
      expect(result[4]).toBeCloseTo(0.964027581, 5);   // tanh(2)
    });

    it('should apply tanh to 2D tensor', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0]).reshape([2, 2]);
      const y = x.tanh();

      expect(y.shape).toEqual([2, 2]);
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(-0.761594156, 5);
      expect(result[1]).toBeCloseTo(0.0, 5);
      expect(result[2]).toBeCloseTo(0.761594156, 5);
      expect(result[3]).toBeCloseTo(0.964027581, 5);
    });

    it('should apply tanh to 3D tensor', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([2, 2, 2]);
      const y = x.tanh();

      expect(y.shape).toEqual([2, 2, 2]);
      expect(y.toArray().length).toBe(8);
    });
  });

  describe('Tanh Properties', () => {
    it('should return values in range [-1, 1]', () => {
      const x = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]);
      const y = x.tanh();
      const result = y.toArray();

      result.forEach(val => {
        expect(val).toBeGreaterThanOrEqual(-1);
        expect(val).toBeLessThanOrEqual(1);
      });
    });

    it('should be an odd function: tanh(-x) = -tanh(x)', () => {
      const x = torch.tensor([2.0]);
      const y = torch.tensor([-2.0]);

      const tanh_x = x.tanh().toArray()[0];
      const tanh_neg_x = y.tanh().toArray()[0];

      expect(tanh_neg_x).toBeCloseTo(-tanh_x, 5);
    });

    it('should approach -1 for large negative values', () => {
      const x = torch.tensor([-10.0, -20.0]);
      const y = x.tanh();
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(-1.0, 4);
      expect(result[1]).toBeCloseTo(-1.0, 4);
    });

    it('should approach 1 for large positive values', () => {
      const x = torch.tensor([10.0, 20.0]);
      const y = x.tanh();
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(1.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });

    it('should return 0 for input 0', () => {
      const x = torch.tensor([0.0]);
      const y = x.tanh();

      expect(y.toArray()[0]).toBeCloseTo(0.0, 10);
    });
  });

  describe('Tanh with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0]).float();
      const y = x.tanh();

      expect(y.dtype).toBe('float32');
      expect(y.toArray()[0]).toBeCloseTo(0.761594156, 5);
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0]).double();
      const y = x.tanh();

      expect(y.dtype).toBe('float64');
      expect(y.toArray()[0]).toBeCloseTo(0.761594156, 5);
    });

    it('should work with int converted to float', () => {
      const x = torch.tensor([1.0, 2.0]).int().float();
      const y = x.tanh();

      expect(y.dtype).toBe('float32');
      expect(y.toArray()[0]).toBeCloseTo(0.761594156, 5);
    });
  });

  describe('Tanh with Gradient Tracking', () => {
    it('should track gradients when input requires_grad is true', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });
      const y = x.tanh();

      expect(y.requires_grad).toBe(true);
    });

    it('should not track gradients when input requires_grad is false', () => {
      const x = torch.tensor([1.0, 2.0]);
      const y = x.tanh();

      expect(y.requires_grad).toBe(false);
    });

    it('should support backward pass', () => {
      const x = torch.tensor([1.0], { requires_grad: true });
      const y = x.tanh();

      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();

      // Gradient of tanh: 1 - tanh(x)^2
      const tanh_val = 0.761594156;
      const expected_grad = 1 - tanh_val * tanh_val;
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });
  });

  describe('Tanh Chaining', () => {
    it('should chain with other operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);
      const y = x.mul(2).tanh().add(0.5);

      expect(y.shape).toEqual([3]);
      const result = y.toArray();
      result.forEach(val => {
        expect(val).toBeGreaterThan(-0.5);
        expect(val).toBeLessThan(1.5);
      });
    });

    it('should work in neural network forward pass', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { requires_grad: true });

      const h = x.mul(w1).tanh();
      const output = h.sum();

      expect(output.requires_grad).toBe(true);
      expect(h.toArray().length).toBe(3);
    });

    it('should compose with relu', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]);
      const y = x.relu().tanh();

      // relu zeros out negatives, then tanh applied
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.0, 5); // tanh(relu(-2)) = tanh(0)
      expect(result[1]).toBeCloseTo(0.0, 5); // tanh(relu(-1)) = tanh(0)
      expect(result[2]).toBeCloseTo(0.0, 5); // tanh(relu(0)) = tanh(0)
      expect(result[3]).toBeCloseTo(0.761594156, 5); // tanh(relu(1)) = tanh(1)
      expect(result[4]).toBeCloseTo(0.964027581, 5); // tanh(relu(2)) = tanh(2)
    });

    it('should compose with sigmoid', () => {
      const x = torch.tensor([1.0, 2.0]);
      const y = x.sigmoid().tanh();

      // sigmoid outputs (0, 1), tanh maps to approximately (0, 0.76)
      const result = y.toArray();
      result.forEach(val => {
        expect(val).toBeGreaterThan(0);
        expect(val).toBeLessThan(0.77);
      });
    });
  });

  describe('Tanh Edge Cases', () => {
    it('should handle zero tensor', () => {
      const x = torch.tensor([0.0, 0.0, 0.0]);
      const y = x.tanh();

      y.toArray().forEach(val => {
        expect(val).toBeCloseTo(0.0, 10);
      });
    });

    it('should handle single element tensor', () => {
      const x = torch.tensor([3.0]);
      const y = x.tanh();

      expect(y.toArray()[0]).toBeCloseTo(0.995054754, 5);
    });

    it('should preserve tensor shape', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1 - 1.0);
        const x = torch.tensor(data).reshape(shape);
        const y = x.tanh();

        expect(y.shape).toEqual(shape);
      });
    });
  });
});
