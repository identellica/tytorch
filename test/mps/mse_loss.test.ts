import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('MPS: mse_loss', () => {
  describe('MPS MSE Loss Basic', () => {
    it('should compute MSE loss on MPS', () => {
      const predictions = torch.tensor([2.5, 0.0, 2.0, 8.0], { device: 'mps' });
      const targets = torch.tensor([3.0, -0.5, 2.0, 7.0], { device: 'mps' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.toArray()[0]).toBeCloseTo(0.375, 5);
    });

    it('should work with different reductions on MPS', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'mps' });

      const loss_mean = predictions.mse_loss(targets, "mean");
      const loss_sum = predictions.mse_loss(targets, "sum");
      const loss_none = predictions.mse_loss(targets, "none");

      expectDevice(loss_mean, 'mps');
      expectDevice(loss_sum, 'mps');
      expectDevice(loss_none, 'mps');
    });

    it('should work with 2D tensors on MPS', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0, 4.0], { device: 'mps' }).reshape([2, 2]);
      const targets = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' }).reshape([2, 2]);
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.toArray()[0]).toBeCloseTo(0.25, 5);
    });
  });

  describe('MPS MSE Loss with Gradient', () => {
    it('should track gradients on MPS', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'mps' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.requires_grad).toBe(true);
    });

    it('should compute gradients on MPS', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const targets = torch.tensor([1.5, 2.5, 3.5], { device: 'mps' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      loss.backward();

      const grad = predictions.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');
    });
  });

  describe('MPS MSE Loss Chaining', () => {
    it('should chain with other MPS operations', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const targets = torch.tensor([2.0, 3.0, 4.0], { device: 'mps' });
      const loss = predictions.mul(2).mse_loss(targets);

      expectDevice(loss, 'mps');
    });

    it('should work in training pattern on MPS', () => {
      const predictions = torch.tensor([2.0, 4.0, 6.0], { device: 'mps', requires_grad: true });
      const targets = torch.tensor([1.0, 3.0, 5.0], { device: 'mps' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.requires_grad).toBe(true);
    });
  });

  describe('MPS MSE Loss Edge Cases', () => {
    it('should handle perfect predictions on MPS', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const targets = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.toArray()[0]).toBeCloseTo(0.0, 5);
    });

    it('should preserve MPS device through operations', () => {
      const predictions = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const targets = torch.tensor([2.0, 3.0, 4.0], { device: 'mps' });
      const loss = predictions.relu().mse_loss(targets);

      expectDevice(loss, 'mps');
    });

    it('should handle batch processing on MPS', () => {
      const predictions = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0
      ], { device: 'mps' }).reshape([2, 3]);

      const targets = torch.tensor([
        1.1, 2.1, 3.1,
        4.1, 5.1, 6.1
      ], { device: 'mps' }).reshape([2, 3]);

      const loss = predictions.mse_loss(targets);

      expectDevice(loss, 'mps');
      expect(loss.toArray()[0]).toBeCloseTo(0.01, 5);
    });
  });
});
