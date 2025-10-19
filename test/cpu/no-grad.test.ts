import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: noGrad', () => {
  describe('CPU No Grad Operations', () => {
    it('should disable gradients on CPU tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expectDevice(y, 'cpu');
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([2.0, 4.0, 6.0]);
      });
    });

    it('should preserve CPU device in noGrad context', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.add(1);
        const z = y.mul(2);

        expectDevice(y, 'cpu');
        expectDevice(z, 'cpu');
        expect(y.requires_grad).toBe(false);
        expect(z.requires_grad).toBe(false);
      });
    });

    it('should restore gradient tracking after noGrad on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
      });

      const z = x.mul(3);
      expectDevice(z, 'cpu');
      expect(z.requires_grad).toBe(true);
    });
  });

  describe('CPU Gradient Flow', () => {
    it('should prevent gradient computation in noGrad on CPU', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        const z = y.add(1);
        const w = z.sum();

        expectDevice(w, 'cpu');
        expect(w.requires_grad).toBe(false);
        // Cannot call backward on tensor without requires_grad
      });
    });

    it('should work with mixed gradient tracking on CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'cpu', requires_grad: true });

      // Operation before noGrad
      const y1 = x.mul(2);
      expect(y1.requires_grad).toBe(true);

      torch.noGrad(() => {
        // Operation inside noGrad
        const y2 = x.mul(3);
        expect(y2.requires_grad).toBe(false);
      });

      // Operation after noGrad
      const y3 = x.mul(4);
      expect(y3.requires_grad).toBe(true);
    });
  });

  describe('CPU Complex Computation', () => {
    it('should work with multi-layer computation on CPU', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const h1 = x.mul(2);
        const h2 = h1.relu();
        const h3 = h2.add(1);
        const output = h3.sum();

        expectDevice(output, 'cpu');
        expect(output.requires_grad).toBe(false);
        expect(output.toArray()).toEqual([11.0]); // (2+1) + (0+1) + (6+1) = 11
      });
    });

    it('should work with matmul on CPU in noGrad', () => {
      const a = torch.ones([2, 3], { device: 'cpu', requires_grad: true });
      const b = torch.ones([3, 2], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const c = a.matmul(b);
        expectDevice(c, 'cpu');
        expect(c.requires_grad).toBe(false);
        expect(c.shape).toEqual([2, 2]);
      });
    });
  });

  describe('CPU Shape Operations in No Grad', () => {
    it('should work with reshape on CPU', () => {
      const x = torch.ones([2, 3], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.reshape([6]);
        expectDevice(y, 'cpu');
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([6]);
      });
    });

    it('should work with transpose on CPU', () => {
      const x = torch.ones([3, 4], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const y = x.transpose(0, 1);
        expectDevice(y, 'cpu');
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([4, 3]);
      });
    });
  });

  describe('CPU Inference Use Case', () => {
    it('should be useful for CPU inference', () => {
      // Simulate model on CPU
      const weights = torch.tensor([0.5, -0.3, 0.8], { device: 'cpu', requires_grad: true });
      const input = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu' });

      torch.noGrad(() => {
        const output = weights.mul(input);
        expectDevice(output, 'cpu');
        expect(output.requires_grad).toBe(false);
      });
    });
  });
});
