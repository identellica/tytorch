import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('CPU: softmax', () => {
  describe('CPU Softmax Basic', () => {
    it('should apply softmax on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.softmax();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
    });

    it('should apply softmax to 2D tensor on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], { device: 'cpu' }).reshape([2, 3]);
      const y = x.softmax(-1);

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 3]);
    });

    it('should apply softmax with different dimensions on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { device: 'cpu' }).reshape([2, 2]);
      const y_dim0 = x.softmax(0);
      const y_dim1 = x.softmax(1);

      expectDevice(y_dim0, 'cpu');
      expectDevice(y_dim1, 'cpu');
    });
  });

  describe('CPU Softmax with Gradient', () => {
    it('should track gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.softmax();

      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.softmax();
      const loss = y.sum();

      expectDevice(loss, 'cpu');
      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'cpu');
    });
  });

  describe('CPU Softmax Classification', () => {
    it('should work for batch classification on CPU', () => {
      const batch = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        0.5, 1.5, 2.5
      ], { device: 'cpu' }).reshape([3, 3]);

      const probs = batch.softmax(-1);

      expectDevice(probs, 'cpu');
      expect(probs.shape).toEqual([3, 3]);

      // Each row should sum to 1
      const result = probs.toArray();
      for (let i = 0; i < 3; i++) {
        const rowSum = result[i*3] + result[i*3+1] + result[i*3+2];
        expect(rowSum).toBeCloseTo(1.0, 5);
      }
    });
  });

  describe('CPU Softmax Edge Cases', () => {
    it('should handle extreme values on CPU', () => {
      const x = torch.tensor([-100.0, 0.0, 100.0], { device: 'cpu' });
      const y = x.softmax();

      expectDevice(y, 'cpu');
      const result = y.toArray();

      // Should not produce NaN or Inf
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // Should sum to 1
      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should preserve CPU device through operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.mul(2).softmax();

      expectDevice(y, 'cpu');
    });
  });
});
