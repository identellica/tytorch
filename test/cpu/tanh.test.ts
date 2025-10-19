import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('CPU: tanh', () => {
  describe('CPU Tanh Basic', () => {
    it('should apply tanh on CPU', () => {
      const x = torch.tensor([0.0], { device: 'cpu' });
      const y = x.tanh();

      expectDevice(y, 'cpu');
      expect(y.toArray()[0]).toBeCloseTo(0.0);
    });

    it('should apply tanh to 1D tensor on CPU', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'cpu' });
      const y = x.tanh();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(-0.964027581, 5);
      expect(result[2]).toBeCloseTo(0.0, 5);
      expect(result[4]).toBeCloseTo(0.964027581, 5);
    });

    it('should apply tanh to 2D tensor on CPU', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { device: 'cpu' }).reshape([2, 2]);
      const y = x.tanh();

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 2]);
      expect(y.toArray()[1]).toBeCloseTo(0.0, 5);
    });
  });

  describe('CPU Tanh with Gradient', () => {
    it('should track gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = x.tanh();

      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on CPU', () => {
      const x = torch.tensor([1.0], { device: 'cpu', requires_grad: true });
      const y = x.tanh();

      expectDevice(y, 'cpu');
      y.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'cpu');

      const tanh_val = 0.761594156;
      const expected_grad = 1 - tanh_val * tanh_val;
      expect(grad!.toArray()[0]).toBeCloseTo(expected_grad, 5);
    });
  });

  describe('CPU Tanh Chaining', () => {
    it('should chain tanh with other CPU operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.mul(2).tanh().add(0.5);

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([3]);
    });

    it('should work in neural network forward pass on CPU', () => {
      const x = torch.tensor([1.0, -1.0, 2.0], { device: 'cpu', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });

      const h = x.mul(w1).tanh();
      const output = h.sum();

      expectDevice(output, 'cpu');
      expect(output.requires_grad).toBe(true);
    });

    it('should compose tanh with relu on CPU', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'cpu' });
      const y = x.relu().tanh();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      expect(result[0]).toBeCloseTo(0.0, 5);
      expect(result[4]).toBeCloseTo(0.964027581, 5);
    });
  });

  describe('CPU Tanh Complex Computation', () => {
    it('should work with multi-layer tanh network on CPU', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });
      const w1 = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });
      const w2 = torch.tensor([0.2, 0.4, -0.1], { device: 'cpu', requires_grad: true });

      const h1 = x.mul(w1).tanh();
      const h2 = h1.mul(w2).tanh();
      const output = h2.sum();

      expectDevice(output, 'cpu');
      expect(output.requires_grad).toBe(true);
      expect(h1.toArray().length).toBe(3);
      expect(h2.toArray().length).toBe(3);
    });

    it('should handle batch processing on CPU', () => {
      const batch = torch.tensor([
        1.0, -1.0, 2.0,
        -2.0, 0.0, 1.5,
        0.5, -0.5, 0.0,
        3.0, -3.0, 1.0
      ], { device: 'cpu' }).reshape([4, 3]);

      const output = batch.tanh();

      expectDevice(output, 'cpu');
      expect(output.shape).toEqual([4, 3]);
      expect(output.toArray().length).toBe(12);

      output.toArray().forEach(val => {
        expect(val).toBeGreaterThan(-1);
        expect(val).toBeLessThan(1);
      });
    });
  });

  describe('CPU Tanh Edge Cases', () => {
    it('should handle extreme values on CPU', () => {
      const x = torch.tensor([-100.0, 100.0], { device: 'cpu' });
      const y = x.tanh();

      expectDevice(y, 'cpu');
      const result = y.toArray();

      expect(result[0]).toBeCloseTo(-1.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);
    });

    it('should preserve CPU device through operations', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu' });
      const y = x.tanh().mul(2).tanh();

      expectDevice(y, 'cpu');
    });
  });
});
