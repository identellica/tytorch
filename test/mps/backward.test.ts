import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: backward', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS backward tests');
    }
  });

  describe('MPS Backward Operations', () => {
    it('should compute gradients on MPS', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(x);
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      const gradValues = x.grad!.toArray();
      expect(gradValues[0]).toBeCloseTo(4.0, 5);
      expect(gradValues[1]).toBeCloseTo(6.0, 5);
    });

    it('should have gradient on same device as tensor', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x, 'mps');
      expectDevice(x.grad!, 'mps');
    });
  });

  describe('MPS Multi-tensor Gradients', () => {
    it('should compute gradients for multiple MPS tensors', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = torch.tensor([3.0, 4.0], { device: 'mps', requires_grad: true });
      const z = x.add(y);
      const w = z.sum();

      w.backward();

      expect(x.grad).not.toBe(null);
      expect(y.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expectDevice(y.grad!, 'mps');
    });
  });

  describe('MPS Backward with Different Dtypes', () => {
    it('should work with float32 on MPS', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', dtype: 'float32', requires_grad: true });
      const y = x.mul(x).sum();

      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expect(x.grad!.dtype).toBe('float32');
    });
  });

  describe('MPS Complex Computation Graph', () => {
    it('should handle complex computation graph on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.add(3);
      const w = z.mul(z);
      const loss = w.sum();

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      // Verify gradient values
      const gradValues = x.grad!.toArray();
      expect(gradValues).toHaveLength(2);
      expect(gradValues[0]).toBeCloseTo(20.0, 5);
      expect(gradValues[1]).toBeCloseTo(28.0, 5);
    });
  });

  describe('Device Transfer with Gradients', () => {
    it('should compute gradients on MPS tensor created directly', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(x);
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      const gradValues = x.grad!.toArray();
      expect(gradValues[0]).toBeCloseTo(4.0, 5);
      expect(gradValues[1]).toBeCloseTo(6.0, 5);
    });

    it('should be able to move gradients from MPS to CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.sum();
      y.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      const grad_cpu = x.grad!.cpu();
      expectDevice(grad_cpu, 'cpu');
      expect(grad_cpu.toArray()).toEqual([1.0, 1.0]);
    });
  });

  describe('MPS Backward Error Cases', () => {
    it('should throw error for MPS tensor without requires_grad', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps' });
      const y = x.sum();

      expect(() => {
        y.backward();
      }).toThrow();
    });
  });
});
