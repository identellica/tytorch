import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: requires_grad', () => {
  describe('Default Behavior', () => {
    it('should default to false for new tensors', () => {
      const t = torch.tensor([1, 2, 3]);
      expect(t.requires_grad).toBe(false);
    });

    it('should default to false for zeros', () => {
      const t = torch.zeros([2, 3]);
      expect(t.requires_grad).toBe(false);
    });

    it('should default to false for ones', () => {
      const t = torch.ones([2, 3]);
      expect(t.requires_grad).toBe(false);
    });
  });

  describe('Setting via Property', () => {
    it('should set requires_grad to true', () => {
      const t = torch.tensor([1, 2, 3]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    it('should set requires_grad to false', () => {
      const t = torch.tensor([1, 2, 3]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      t.requires_grad = false;
      expect(t.requires_grad).toBe(false);
    });

    it('should toggle requires_grad multiple times', () => {
      const t = torch.tensor([1, 2, 3]);
      expect(t.requires_grad).toBe(false);

      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);

      t.requires_grad = false;
      expect(t.requires_grad).toBe(false);

      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });
  });

  describe('Setting via Constructor', () => {
    it('should set requires_grad to true in constructor', () => {
      const t = torch.tensor([1, 2, 3], { requires_grad: true });
      expect(t.requires_grad).toBe(true);
    });

    it('should set requires_grad to false in constructor', () => {
      const t = torch.tensor([1, 2, 3], { requires_grad: false });
      expect(t.requires_grad).toBe(false);
    });

    it('should set requires_grad with other options', () => {
      const t = torch.tensor([1, 2, 3], {
        dtype: 'float32',
        device: 'cpu',
        requires_grad: true
      });
      expect(t.requires_grad).toBe(true);
      expect(t.dtype).toBe('float32');
      expect(t.device).toBe('cpu');
    });

    it('should allow overriding constructor value', () => {
      const t = torch.tensor([1, 2, 3], { requires_grad: true });
      expect(t.requires_grad).toBe(true);
      t.requires_grad = false;
      expect(t.requires_grad).toBe(false);
    });
  });

  describe('With Different Dtypes', () => {
    it('should work with float32', () => {
      const t = torch.tensor([1, 2, 3], { dtype: 'float32' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    it('should work with float64', () => {
      const t = torch.tensor([1, 2, 3], { dtype: 'float64' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    // Note: PyTorch only supports requires_grad for floating point tensors
    // Integer tensors cannot have gradients
  });

  describe('With Different Shapes', () => {
    it('should work with 1D tensors', () => {
      const t = torch.tensor([1, 2, 3, 4, 5]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    it('should work with 2D tensors', () => {
      const t = torch.ones([3, 4]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    it('should work with 3D tensors', () => {
      const t = torch.ones([2, 3, 4]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });

    it('should work with scalar tensors', () => {
      const t = torch.tensor([42]);
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
    });
  });

  describe('After Operations', () => {
    it('should preserve requires_grad after reshape', () => {
      const t = torch.tensor([1, 2, 3, 4, 5, 6], { requires_grad: true });
      const reshaped = t.reshape([2, 3]);
      expect(reshaped.requires_grad).toBe(true);
    });

    it('should preserve requires_grad after transpose', () => {
      const t = torch.ones([2, 3], { requires_grad: true });
      const transposed = t.transpose(0, 1);
      expect(transposed.requires_grad).toBe(true);
    });

    it('should preserve requires_grad after arithmetic operations', () => {
      const t = torch.tensor([1, 2, 3], { requires_grad: true });
      const result = t.add(5);
      expect(result.requires_grad).toBe(true);
    });

    it('should propagate requires_grad when operating on tensors with grad', () => {
      const a = torch.tensor([1, 2, 3], { requires_grad: true });
      const b = torch.tensor([4, 5, 6], { requires_grad: false });
      const result = a.add(b);
      // Result should require grad if any input requires grad
      expect(result.requires_grad).toBe(true);
    });
  });

  describe('Independent Tensors', () => {
    it('should not affect other tensors when setting requires_grad', () => {
      const t1 = torch.tensor([1, 2, 3]);
      const t2 = torch.tensor([4, 5, 6]);

      t1.requires_grad = true;

      expect(t1.requires_grad).toBe(true);
      expect(t2.requires_grad).toBe(false);
    });
  });
});
