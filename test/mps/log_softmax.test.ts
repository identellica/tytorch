import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

function expectDevice(tensor: torch.Tensor, expectedDevice: string) {
  expect(tensor.device).toBe(expectedDevice);
}

describe('MPS: log_softmax', () => {
  describe('MPS Log-Softmax Basic', () => {
    it('should apply log_softmax on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.log_softmax();

      expectDevice(y, 'mps');
      const result = y.toArray();
      const expSum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });

    it('should apply log_softmax to 2D tensor on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], { device: 'mps' }).reshape([2, 3]);
      const y = x.log_softmax(-1);

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 3]);
    });

    it('should apply log_softmax with dim=0 on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { device: 'mps' }).reshape([2, 2]);
      const y = x.log_softmax(0);

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2]);
    });

    it('should apply log_softmax with dim=1 on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { device: 'mps' }).reshape([2, 2]);
      const y = x.log_softmax(1);

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2]);
    });
  });

  describe('MPS Log-Softmax with Gradient', () => {
    it('should track gradients on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.log_softmax();

      expectDevice(y, 'mps');
      expect(y.requires_grad).toBe(true);
    });

    it('should compute gradients on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.log_softmax();
      const loss = y.sum();

      expectDevice(loss, 'mps');
      loss.backward();

      const grad = x.grad;
      expect(grad).toBeDefined();
      expectDevice(grad!, 'mps');
    });

  });

  describe('MPS Log-Softmax Chaining', () => {
    it('should chain log_softmax with other MPS operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.mul(2).log_softmax();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([3]);
    });

    it('should work in neural network forward pass on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const w1 = torch.tensor([0.5, 1.0, 1.5], { device: 'mps', requires_grad: true });

      const logits = x.mul(w1);
      const log_probs = logits.log_softmax();
      const output = log_probs.sum();

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(true);
    });

    it('should compose log_softmax with relu on MPS', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.relu().log_softmax();

      expectDevice(y, 'mps');
      const result = y.toArray();
      const expSum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(expSum).toBeCloseTo(1.0, 5);
    });
  });

  describe('MPS Log-Softmax Classification', () => {
    it('should work for multi-class classification on MPS', () => {
      // Batch of 3 samples, 4 classes each
      const logits = torch.tensor([
        1.0, 2.0, 3.0, 4.0,
        4.0, 3.0, 2.0, 1.0,
        2.0, 2.0, 2.0, 2.0
      ], { device: 'mps' }).reshape([3, 4]);

      const log_probs = logits.log_softmax(-1);

      expectDevice(log_probs, 'mps');
      expect(log_probs.shape).toEqual([3, 4]);

      const result = log_probs.toArray();

      // Each sample should sum to 1 when exponentiated
      for (let i = 0; i < 3; i++) {
        const rowSum = Math.exp(result[i*4]) + Math.exp(result[i*4+1]) +
                       Math.exp(result[i*4+2]) + Math.exp(result[i*4+3]);
        expect(rowSum).toBeCloseTo(1.0, 5);
      }
    });

    it('should handle batch processing on MPS', () => {
      const batch = torch.tensor([
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
        10.0, 11.0, 12.0
      ], { device: 'mps' }).reshape([4, 3]);

      const log_probs = batch.log_softmax(-1);

      expectDevice(log_probs, 'mps');
      expect(log_probs.shape).toEqual([4, 3]);
      expect(log_probs.toArray().length).toBe(12);

      // All values should be log probabilities (negative or zero)
      log_probs.toArray().forEach(val => {
        expect(val).toBeLessThanOrEqual(0);
      });
    });
  });

  describe('MPS Log-Softmax Edge Cases', () => {
    it('should handle extreme values on MPS', () => {
      const x = torch.tensor([-100.0, 0.0, 100.0], { device: 'mps' });
      const y = x.log_softmax();

      expectDevice(y, 'mps');
      const result = y.toArray();

      // Should not produce NaN or Inf
      result.forEach(val => {
        expect(isFinite(val)).toBe(true);
      });

      // exp(log_softmax) should sum to 1
      const sum = result.map(v => Math.exp(v)).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 4);
    });

    it('should preserve MPS device through operations', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const y = x.mul(2).log_softmax().add(-0.1);

      expectDevice(y, 'mps');
    });

    it('should handle uniform input on MPS', () => {
      const x = torch.tensor([5.0, 5.0, 5.0, 5.0], { device: 'mps' });
      const y = x.log_softmax();

      expectDevice(y, 'mps');
      const result = y.toArray();

      // All equal → all should be log(0.25)
      const expected = Math.log(0.25);
      result.forEach(val => {
        expect(val).toBeCloseTo(expected, 5);
      });
    });

    it('should work with different tensor shapes on MPS', () => {
      const shapes = [[5], [3, 4], [2, 3, 4]];

      shapes.forEach(shape => {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = Array.from({ length: size }, (_, i) => i * 0.1);
        const x = torch.tensor(data, { device: 'mps' }).reshape(shape);
        const y = x.log_softmax(-1);

        expectDevice(y, 'mps');
        expect(y.shape).toEqual(shape);
      });
    });
  });
});
