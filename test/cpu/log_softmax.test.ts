import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('CPU: log_softmax', () => {
  describe('CPU Log-Softmax Basic', () => {
    it('should apply log_softmax on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.log_softmax();

      expectDevice(y, 'cpu');
      const result = y.toArray();
      const expSum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });

    it('should apply log_softmax to 2D tensor on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], { device: 'cpu' }).reshape([2, 3]);
      const y = x.log_softmax(-1);

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 3]);
    });

    it('should apply log_softmax with different dimensions on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { device: 'cpu' }).reshape([2, 2]);
      const y_dim0 = x.log_softmax(0);
      const y_dim1 = x.log_softmax(1);

      expectDevice(y_dim0, 'cpu');
      expectDevice(y_dim1, 'cpu');
    });
  });

  describe('CPU Log-Softmax with Gradient', () => {
    it('should track gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.log_softmax();

      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on CPU', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.log_softmax();
      const loss = y.sum();

      expectDevice(loss, 'cpu');
      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'cpu');
    });
  });

  describe('CPU Log-Softmax Classification', () => {
    it('should work for batch classification on CPU', () => {
      const batch = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        0.5, 1.5, 2.5
      ], { device: 'cpu' }).reshape([3, 3]);

      const log_probs = batch.log_softmax(-1);

      expectDevice(log_probs, 'cpu');
      expect(log_probs.shape).toEqual([3, 3]);

      // Each row should sum to 1 when exponentiated
      const result = log_probs.toArray();
      for (let i = 0; i < 3; i++) {
        const rowSum = Math.exp(result[i*3]) + Math.exp(result[i*3+1]) + Math.exp(result[i*3+2]);
        expect(rowSum).toBeCloseTo(1.0, 5);
      }
    });
  });

  describe('CPU Log-Softmax Edge Cases', () => {
    it('should handle extreme values on CPU', () => {
      const x = torch.tensor([-100.0, 0.0, 100.0], { device: 'cpu' });
      const y = x.log_softmax();

      expectDevice(y, 'cpu');
      const result = y.toArray();

      // Should not produce NaN or Inf
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // exp(log_softmax) should sum to 1
      const sum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should preserve CPU device through operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const y = x.mul(2).log_softmax();

      expectDevice(y, 'cpu');
    });
  });
});
