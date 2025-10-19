import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: detach', () => {
  describe('CPU Detach Operations', () => {
    it('should detach CPU tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      expectDevice(z, 'cpu');
      expect(z.requires_grad).toBe(false);
      expect(z.toArray()).toEqual([2.0, 4.0, 6.0]);
    });

    it('should preserve CPU device', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = x.detach();

      expectDevice(x, 'cpu');
      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(false);
    });
  });

  describe('CPU Gradient Flow', () => {
    it('should prevent gradient flow through detached CPU tensor', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();
      const w = z.mul(3);

      expectDevice(w, 'cpu');
      expect(w.requires_grad).toBe(false);
    });

    it('should allow gradients before detach on CPU', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z = y.detach();

      const loss = y.sum();
      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expect(x.grad!.toArray()).toEqual([2.0, 2.0]);
    });
  });

  describe('CPU Complex Computation', () => {
    it('should work in multi-layer CPU computation', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });
      const h1 = x.mul(2);
      const h1_detached = h1.detach();
      const h2 = h1.relu();  // Using h1, not h1_detached
      const loss = h2.sum();

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expectDevice(h1_detached, 'cpu');
      expect(h1_detached.requires_grad).toBe(false);
    });

    it('should handle mixed tracked and untracked paths on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });
      const y = x.mul(2);
      const z_tracked = y.add(1);
      const z_detached = y.detach();

      expect(z_tracked.requires_grad).toBe(true);
      expect(z_detached.requires_grad).toBe(false);
      expectDevice(z_tracked, 'cpu');
      expectDevice(z_detached, 'cpu');
    });
  });

  describe('CPU Shape Operations', () => {
    it('should work with 2D CPU tensors', () => {
      const x = torch.ones([3, 4], { device: 'cpu', requires_grad: true });
      const y = x.detach();

      expectDevice(y, 'cpu');
      expect(y.requires_grad).toBe(false);
      expect(y.shape).toEqual([3, 4]);
    });

    it('should work after reshape on CPU', () => {
      const x = torch.ones([2, 3], { device: 'cpu', requires_grad: true });
      const y = x.reshape([6]);
      const z = y.detach();

      expectDevice(z, 'cpu');
      expect(z.requires_grad).toBe(false);
      expect(z.shape).toEqual([6]);
    });
  });
});
