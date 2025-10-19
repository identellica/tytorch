import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('CPU: mse_loss', () => {
  describe('CPU MSE Loss Basic', () => {
    it('should compute MSE loss on CPU', () => {
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0], { device: 'cpu' });
      const targets = torch.tensor([3.0, -0.5, 2.0, 7.0], { device: 'cpu' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'cpu');
      expect(loss.toArray()[0]).toBeCloseTo(0.375, 5);
    });

    it('should work with different reductions on CPU', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });

      const loss_mean = predictions.mse_loss(targets, "mean");
      const loss_sum = predictions.mse_loss(targets, "sum");
      const loss_none = predictions.mse_loss(targets, "none");

      expectDevice(loss_mean, 'cpu');
      expectDevice(loss_sum, 'cpu');
      expectDevice(loss_none, 'cpu');
    });
  });

  describe('CPU MSE Loss with Gradient', () => {
    it('should track gradients on CPU', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'cpu');
      expect(loss.requires_grad).toBe(true);
    });

    it('should compute gradients on CPU', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'cpu');
      loss.backward();

      const grad = predictions.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'cpu');
    });
  });

  describe('CPU MSE Loss Edge Cases', () => {
    it('should handle perfect predictions on CPU', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const targets = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'cpu');
      expect(loss.toArray()[0]).toBeCloseTo(0.0, 5);
    });

    it('should preserve CPU device through operations', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });
      const targets = torch.tensor([2.0, 3.0, 4.0], { device: 'cpu' });
      const loss = predictions.mul(2).mse_loss(targets);

      expectDevice(loss, 'cpu');
    });
  });
});
