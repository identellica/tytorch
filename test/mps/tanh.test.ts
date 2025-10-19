import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('MPS: tanh', () => {
  describe('MPS Tanh Basic', () => {
    it('should apply tanh on MPS', () => {
      const x = torch.tensor([0.0], { device: 'mps' });
      const y = x.tanh();

      expectDevice(y, 'mps');
      expect(y.toArray()[0]).toBeCloseTo(0.0);
    });

    it('should apply tanh to 1D tensor on MPS', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.tanh();

      expectDevice(y, 'mps');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(-0.964027581, 5);
      expect(result[2]).toBeCloseTo(0.0, 5);
      expect(result[4]).toBeCloseTo(0.964027581, 5);
    });

    it('should apply tanh to 2D tensor on MPS', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { device: 'mps' }).reshape([2, 2]);
      const y = x.tanh();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2]);
      expect(y.toArray()[1]).toBeCloseTo(0.0, 5);
    });

    it('should apply tanh to 3D tensor on MPS', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], { device: 'mps' }).reshape([2, 2, 2]);
      const y = x.tanh();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2, 2]);
      expect(y.toArray().length).toBe(8);
    });
  });

  describe('MPS Tanh with Gradient', () => {
    it('should track gradients on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.tanh();

      expectDevice(y, 'mps');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on MPS', () => {
      const x = torch.tensor([1.0], { device: 'mps', requires_grad: true });
      const y = x.tanh();

      expectDevice(y, 'mps');
      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');

      const tanh_val = 0.761594156;
      const expected_grad = 1 - tanh_val * tanh_val;
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });

    it('should compute gradients for multi-element tensor on MPS', () => {
      const x = torch.tensor([0.0, 1.0, -1.0], { device: 'mps', requires_grad: true });
      const y = x.tanh();
      const loss = y.sum();

      expectDevice(loss, 'mps');
      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');

      const grad_arr = grad!.toArray();
      expect(grad_arr.length).toBe(3);
      // Gradient of tanh is 1 - tanh(x)^2, max at x=0
      expect(grad_arr[0]).toBeCloseTo(1.0, 5); // At x=0
      grad_arr.forEach(g => {
        expect(g).toBeGreaterThan(0);
        expect(g).toBeLessThanOrEqual(1.0);
      });
    });
  });

  describe('MPS Tanh Chaining', () => {
    it('should chain tanh with other MPS operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.mul(2).tanh().add(0.5);

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([3]);
    });

    it('should work in neural network forward pass on MPS', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { device: 'mps', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });

      const h = x.mul(w1).tanh();
      const output = h.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);
    });

    it('should compose tanh with relu on MPS', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.relu().tanh();

      expectDevice(y, 'mps');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.0, 5);
      expect(result[4]).toBeCloseTo(0.964027581, 5);
    });

    it('should chain multiple tanh operations on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.tanh().tanh(); // Double tanh

      expectDevice(y, 'mps');
      // Double tanh should compress values more towards 0
      y.toArray().forEach(val => {
        expect(val).toBeGreaterThan(-1);
        expect(val).toBeLessThan(1);
      });
    });
  });

  describe('MPS Tanh Complex Computation', () => {
    it('should work with multi-layer tanh network on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });
      const w2 = torch.tensor([0.2, 0.4, -0.1], { device: 'mps', requires_grad: true });

      const h1 = x.mul(w1).tanh();
      const h2 = h1.mul(w2).tanh();
      const output = h2.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);
      expect(h1.toArray().length).toBe(3);
      expect(h2.toArray().length).toBe(3);
    });

    it('should handle batch processing on MPS', () => {
      const batch = torch.tensor([
        1.0, -1.0, 2.0,
        -2.0, 0.0, 1.5,
        0.5, -0.5, 0.0,
        3.0, -3.0, 1.0
      ], { device: 'mps' }).reshape([4, 3]);

      const output = batch.tanh();

      expectDevice(output, 'mps');
      expect(output.shape).toEqual([4, 3]);
      expect(output.toArray().length).toBe(12);

      output.toArray().forEach(val => {
        expect(val).toBeGreaterThan(-1);
        expect(val).toBeLessThan(1);
      });
    });

    it('should work with full neural network on MPS', () => {
      const x = torch.tensor([0.5, -0.3, 0.8, -0.2], { device: 'mps', requires_grad: true });

      const w1 = torch.tensor([
        0.1, 0.2, -0.1,
        -0.2, 0.3, 0.1,
        0.15, -0.1, 0.2,
        0.05, 0.1, -0.15
      ], { device: 'mps', requires_grad: true }).reshape([4, 3]);

      const h1 = x.reshape([1, 4]).matmul(w1).tanh();

      const w2 = torch.tensor([
        0.2, -0.1,
        -0.15, 0.25,
        0.1, 0.05
      ], { device: 'mps', requires_grad: true }).reshape([3, 2]);

      const h2 = h1.matmul(w2).tanh();
      const output = h2.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);

      output.backward();
      expect(x.grad).toBeDefined();
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS Tanh Edge Cases', () => {
    it('should handle extreme values on MPS', () => {
      const x = torch.tensor([-100.0, 100.0], { device: 'mps' });
      const y = x.tanh();

      expectDevice(y, 'mps');
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(-1.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });

    it('should preserve MPS device through operations', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps' });
      const y = x.tanh().mul(2).tanh();

      expectDevice(y, 'mps');
    });

    it('should handle zero tensor on MPS', () => {
      const x = torch.tensor([0.0, 0.0, 0.0], { device: 'mps' });
      const y = x.tanh();

      expectDevice(y, 'mps');
      y.toArray().forEach(val => {
        expect(val).toBeCloseTo(0.0, 10);
      });
    });

    it('should work with different tensor shapes on MPS', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1 - 1.0);
        const x = torch.tensor(data, { device: 'mps' }).reshape(shape);
        const y = x.tanh();

        expectDevice(y, 'mps');
        expect(y.shape).toEqual(shape);
      });
    });
  });

  describe('MPS Tanh Properties', () => {
    it('should maintain tanh odd function property on MPS', () => {
      const x = torch.tensor([2.0], { device: 'mps' });
      const y = torch.tensor([-2.0], { device: 'mps' });

      const tanh_x = x.tanh().toArray()[0];
      const tanh_neg_x = y.tanh().toArray()[0];

      expect(tanh_neg_x).toBeCloseTo(-tanh_x, 5);
    });

    it('should have maximum gradient at zero on MPS', () => {
      const x = torch.tensor([0.0], { device: 'mps', requires_grad: true });
      const y = x.tanh();

      y.backward();

      const grad = x.grad!.toArray()[0];
      // Gradient at x=0 is 1 - tanh(0)^2 = 1 - 0 = 1
      expect(grad).toBeCloseTo(1.0, 5);
    });
  });
});
