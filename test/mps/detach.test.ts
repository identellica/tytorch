import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: detach', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS detach tests');
    }
  });

  describe('MPS Detach Operations', () => {
    it('should detach MPS tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([2.0, 4.0, 6.0]);
    });

    it('should preserve MPS device', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.detach();

      expectDevice(x, 'mps');
      expectDevice(y, 'mps');
      expect(y.requires_grad).toBe(false);
    });
  });

  describe('MPS Gradient Flow', () => {
    it('should prevent gradient flow through detached MPS tensor', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();
      const w = z.mul(3);

      expectDevice(w, 'mps');
      expect(w.requires_grad).toBe(false);
    });

    it('should allow gradients before detach on MPS', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      const loss = y.sum();
      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expect(x.grad!.toArray()).toEqual([2.0, 2.0]);
    });
  });

  describe('MPS Complex Computation', () => {
    it('should work in multi-layer MPS computation', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const h1 = x.mul(2);
      const h1_detached = h1.detach();
      const h2 = h1.relu();  // Using h1, not h1_detached
      const loss = h2.sum();

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expectDevice(h1_detached, 'mps');
      expect(h1_detached.requires_grad).toBe(false);
    });

    it('should handle mixed tracked and untracked paths on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z_tracked = y.add(1);
      const z_detached = y.detach();

      expect(z_tracked.requires_grad).toBe(true);
      expect(z_detached.requires_grad).toBe(false);
      expectDevice(z_tracked, 'mps');
      expectDevice(z_detached, 'mps');
    });
  });

  describe('MPS Shape Operations', () => {
    it('should work with 2D MPS tensors', () => {
      const x = torch.ones([3, 4], { device: 'mps', requires_grad: true });
      const y = x.detach();

      expectDevice(y, 'mps');
      expect(y.requires_grad).toBe(false);
      expect(y.shape).toEqual([3, 4]);
    });

    it('should work after reshape on MPS', () => {
      const x = torch.ones([2, 3], { device: 'mps', requires_grad: true });
      const y = x.reshape([6]);
      const z = y.detach();

      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(false);
      expect(z.shape).toEqual([6]);
    });
  });

  describe('MPS Device Transfer', () => {
    it('should work after detach then transfer to CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });
      const y = x.detach();
      const z = y.cpu();

      expectDevice(z, 'cpu');
      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([1.0, 2.0]);
    });

    it('should work with tensor created on MPS then detached', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(false);

      // Can transfer to CPU for inspection
      const z_cpu = z.cpu();
      expectDevice(z_cpu, 'cpu');
      expect(z_cpu.toArray()).toEqual([2.0, 4.0, 6.0]);
    });
  });

  describe('MPS with ReLU', () => {
    it('should work with ReLU on MPS before detach', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.relu();
      const z = y.detach();

      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([1.0, 0.0, 3.0]);
    });

    it('should work with ReLU on MPS after detach', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.detach();
      const z = y.relu();

      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([1.0, 0.0, 3.0]);
    });
  });

  describe('MPS Use Cases', () => {
    it('should be useful for MPS inference', () => {
      const weights = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });
      const weightsForInference = weights.detach();
      const input = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
      const output = weightsForInference.mul(input);

      expectDevice(output, 'mps');
      expect(output.requires_grad).toBe(false);
    });
  });
});
