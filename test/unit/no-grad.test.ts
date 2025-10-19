import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: noGrad', () => {
  describe('Basic No Grad Context', () => {
    it('should disable gradient tracking inside noGrad', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
      });
    });

    it('should re-enable gradient tracking after noGrad', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
      });

      // After the context, gradient tracking should be restored
      const z = x.mul(3);
      expect(z.requires_grad).toBe(true);
    });

    it('should work with nested operations inside noGrad', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2);
        const z = y.add(1);
        const w = z.div(2);

        expect(y.requires_grad).toBe(false);
        expect(z.requires_grad).toBe(false);
        expect(w.requires_grad).toBe(false);
        expect(w.toArray()).toEqual([1.5, 2.5]);
      });
    });
  });

  describe('No Grad with Multiple Tensors', () => {
    it('should disable gradients for all operations', () => {
      const a = torch.tensor([1.0, 2.0], { requires_grad: true });
      const b = torch.tensor([3.0, 4.0], { requires_grad: true });

      torch.noGrad(() => {
        const c = a.add(b);
        const d = c.mul(2);

        expect(c.requires_grad).toBe(false);
        expect(d.requires_grad).toBe(false);
      });
    });

    it('should work with matmul operations', () => {
      const a = torch.ones([2, 3], { requires_grad: true });
      const b = torch.ones([3, 2], { requires_grad: true });

      torch.noGrad(() => {
        const c = a.matmul(b);
        expect(c.requires_grad).toBe(false);
        expect(c.shape).toEqual([2, 2]);
      });
    });
  });

  describe('No Grad with Reductions', () => {
    it('should work with sum reduction', () => {
      const x = torch.tensor([1.0, 2.0, 3.0, 4.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.sum();
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([10.0]);
      });
    });

    it('should work with mean reduction', () => {
      const x = torch.tensor([2.0, 4.0, 6.0, 8.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.mean();
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([5.0]);
      });
    });
  });

  describe('No Grad with Shape Operations', () => {
    it('should work with reshape', () => {
      const x = torch.ones([2, 3], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.reshape([6]);
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([6]);
      });
    });

    it('should work with transpose', () => {
      const x = torch.ones([2, 3], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.transpose(0, 1);
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([3, 2]);
      });
    });

    it('should work with unsqueeze', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.unsqueeze(0);
        // View operations inherit requires_grad from input even in no_grad
        expect(y.requires_grad).toBe(true);
        expect(y.shape).toEqual([1, 3]);
      });
    });
  });

  describe('No Grad with Activations', () => {
    it('should work with ReLU', () => {
      const x = torch.tensor([-1.0, 0.0, 1.0, 2.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.relu();
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([0.0, 0.0, 1.0, 2.0]);
      });
    });

    it('should work with chained activations and operations', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { requires_grad: true });

      torch.noGrad(() => {
        const y = x.mul(2).relu().add(1);
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([3.0, 1.0, 7.0]);
      });
    });
  });

  describe('No Grad with Tensors Without requires_grad', () => {
    it('should work with tensors that do not require grad', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: false });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([2.0, 4.0, 6.0]);
      });
    });

    it('should work with default tensors', () => {
      const x = torch.tensor([1.0, 2.0, 3.0]);

      torch.noGrad(() => {
        const y = x.add(1);
        expect(y.requires_grad).toBe(false);
        expect(y.toArray()).toEqual([2.0, 3.0, 4.0]);
      });
    });
  });

  describe('No Grad Use Cases', () => {
    it('should be useful for inference', () => {
      // Simulate model weights
      const weights = torch.tensor([0.5, -0.3, 0.8], { requires_grad: true });
      const input = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });

      torch.noGrad(() => {
        // Inference: compute output without tracking gradients
        const output = weights.mul(input);
        expect(output.requires_grad).toBe(false);
        const result = output.toArray();
        expect(result[0]).toBeCloseTo(0.5);
        expect(result[1]).toBeCloseTo(-0.6);
        expect(result[2]).toBeCloseTo(2.4);
      });
    });

    it('should be useful for evaluation loops', () => {
      const x = torch.tensor([1.0, 2.0, 3.0], { requires_grad: true });
      const w = torch.tensor([0.5, 0.5, 0.5], { requires_grad: true });

      torch.noGrad(() => {
        // Forward pass without gradient tracking
        const hidden = x.mul(w);
        const activated = hidden.relu();
        const loss = activated.sum();

        expect(hidden.requires_grad).toBe(false);
        expect(activated.requires_grad).toBe(false);
        expect(loss.requires_grad).toBe(false);
      });
    });
  });

  describe('No Grad State Restoration', () => {
    it('should restore gradient tracking after exception in callback', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true });

      try {
        torch.noGrad(() => {
          const y = x.mul(2);
          expect(y.requires_grad).toBe(false);
          throw new Error('Test error');
        });
      } catch (e) {
        // Gradient tracking should be restored even after exception
        const z = x.mul(3);
        expect(z.requires_grad).toBe(true);
      }
    });
  });

  describe('No Grad with Different Dtypes', () => {
    it('should work with float32', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float32' });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
        expect(y.dtype).toBe('float32');
      });
    });

    it('should work with float64', () => {
      const x = torch.tensor([1.0, 2.0], { requires_grad: true, dtype: 'float64' });

      torch.noGrad(() => {
        const y = x.mul(2);
        expect(y.requires_grad).toBe(false);
        expect(y.dtype).toBe('float64');
      });
    });
  });
});
