import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: noGrad', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS noGrad tests');
    }
  });

  describe('MPS No Grad Operations', () => {
    it('should disable gradients on MPS tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expectDevice(y, 'mps');
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([2.0, 4.0, 6.0]);
      });
    });

    it('should preserve MPS device in noGrad context', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.add(1);
        const z = y.mul(2);

        expectDevice(y, 'mps');
        expectDevice(z, 'mps');
        expect(y.requires_grad).toBe(false);
        expect(z.requires_grad).toBe(false);
      });
    });

    it('should restore gradient tracking after noGrad on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
      });

      const z = x.mul(3);
      expectDevice(z, 'mps');
      expect(z.requires_grad).toBe(true);
    });
  });

  describe('MPS Gradient Flow', () => {
    it('should prevent gradient computation in noGrad on MPS', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        const z = y.add(1);
        const w = z.sum();

        expectDevice(w, 'mps');
        expect(w.requires_grad).toBe(false);
      });
    });

    it('should work with mixed gradient tracking on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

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

    it('should allow gradients before noGrad context on MPS', () => {
      const x = torch.tensor([2.0, 3.0], { device: 'mps', requires_grad: true });
      const y = x.mul(2);

      // Compute gradient before noGrad
      y.sum().backward();
      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');

      // Clear gradient
      x.zeroGrad();

      torch.noGrad(() => {
        const z = x.mul(3);
        expect(z.requires_grad).toBe(false);
      });
    });
  });

  describe('MPS Complex Computation', () => {
    it('should work with multi-layer computation on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const h1 = x.mul(2);
        const h2 = h1.relu();
        const h3 = h2.add(1);
        const output = h3.sum();

        expectDevice(output, 'mps');
        expect(output.requires_grad).toBe(false);
        expect(output.toArray()).toEqual([11.0]); // (2+1) + (0+1) + (6+1) = 11
      });
    });

    it('should work with matmul on MPS in noGrad', () => {
      const a = torch.ones([2, 3], { device: 'mps', requires_grad: true });
      const b = torch.ones([3, 2], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const c = a.matmul(b);
        expectDevice(c, 'mps');
        expect(c.requires_grad).toBe(false);
        expect(c.shape).toEqual([2, 2]);
      });
    });

    it('should handle mixed tracked and untracked paths on MPS', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      const y_tracked = x.mul(2);
      expect(y_tracked.requires_grad).toBe(true);

      torch.noGrad(() => {
        const y_untracked = x.mul(3);
        expect(y_untracked.requires_grad).toBe(false);
        expectDevice(y_untracked, 'mps');
      });

      expectDevice(y_tracked, 'mps');
    });
  });

  describe('MPS Shape Operations in No Grad', () => {
    it('should work with reshape on MPS', () => {
      const x = torch.ones([2, 3], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.reshape([6]);
        expectDevice(y, 'mps');
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([6]);
      });
    });

    it('should work with transpose on MPS', () => {
      const x = torch.ones([3, 4], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.transpose(0, 1);
        expectDevice(y, 'mps');
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([4, 3]);
      });
    });

    it('should work with unsqueeze on MPS', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.unsqueeze(0);
        expectDevice(y, 'mps');
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([1, 3]);
      });
    });
  });

  describe('MPS with ReLU in No Grad', () => {
    it('should work with ReLU on MPS in noGrad', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.relu();
        expectDevice(y, 'mps');
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([1.0, 0.0, 3.0]);
      });
    });

    it('should work with chained operations and ReLU on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2).relu().add(1);
        expectDevice(y, 'mps');
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([3.0, 1.0, 7.0]);
      });
    });
  });

  describe('MPS Device Transfer with No Grad', () => {
    it('should work after noGrad then transfer to CPU', () => {
      const x = torch.tensor([1.0, 2.0], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
        expectDevice(y, 'mps');

        const y_cpu = y.cpu();
        expectDevice(y_cpu, 'cpu');
        expect(y_cpu.requires_grad).toBe(false);
        expect(y_cpu.toArray()).toEqual([2.0, 4.0]);
      });
    });

    it('should work with tensor transferred to MPS inside noGrad', () => {
      const x_cpu = torch.tensor([1.0, 2.0, 3.0], { device: 'cpu', requires_grad: true });

      torch.noGrad(() => {
        const x_mps = x_cpu.mps();
        const y = x_mps.mul(2);

        expectDevice(y, 'mps');
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([2.0, 4.0, 6.0]);
      });
    });
  });

  describe('MPS Inference Use Case', () => {
    it('should be useful for MPS inference', () => {
      // Simulate model on MPS
      const weights = torch.tensor([0.5, -0.3, 0.8], { device: 'mps', requires_grad: true });
      const input = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });

      torch.noGrad(() => {
        const output = weights.mul(input);
        expectDevice(output, 'mps');
        expect(output.requires_grad).toBe(false);
        const result = output.toArray();
        expect(result[0]).toBeCloseTo(0.5);
        expect(result[1]).toBeCloseTo(-0.6);
        expect(result[2]).toBeCloseTo(2.4);
      });
    });

    it('should be useful for batch inference on MPS', () => {
      const weights = torch.tensor([0.5, 0.5, 0.5], { device: 'mps', requires_grad: true });

      torch.noGrad(() => {
        // Process multiple inputs without gradient tracking
        const input1 = torch.tensor([1.0, 2.0, 3.0], { device: 'mps' });
        const input2 = torch.tensor([4.0, 5.0, 6.0], { device: 'mps' });

        const out1 = weights.mul(input1);
        const out2 = weights.mul(input2);

        expect(out1.requires_grad).toBe(false);
        expect(out2.requires_grad).toBe(false);
        expectDevice(out1, 'mps');
        expectDevice(out2, 'mps');
      });
    });
  });
});
