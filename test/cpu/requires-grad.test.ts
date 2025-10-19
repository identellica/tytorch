import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: requires_grad', () => {
  describe('Default Behavior', () => {
    it('should default to false for new tensors on CPU', () => {
      const t = torch.tensor([1, 2, 3], { device: 'cpu' });
      expect(t.requires_grad).toBe(false);
      expectDevice(t, 'cpu');
    });

    it('should default to false for zeros on CPU', () => {
      const t = torch.zeros([2, 3], { device: 'cpu' });
      expect(t.requires_grad).toBe(false);
      expectDevice(t, 'cpu');
    });
  });

  describe('Setting via Property', () => {
    it('should set requires_grad to true on CPU', () => {
      const t = torch.tensor([1, 2, 3], { device: 'cpu' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'cpu');
    });

    it('should toggle requires_grad on CPU', () => {
      const t = torch.tensor([1, 2, 3], { device: 'cpu' });
      expect(t.requires_grad).toBe(false);

      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);

      t.requires_grad = false;
      expect(t.requires_grad).toBe(false);
    });
  });

  describe('Setting via Constructor', () => {
    it('should set requires_grad to true in constructor on CPU', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'cpu');
    });

    it('should set requires_grad with other CPU options', () => {
      const t = torch.tensor([1, 2, 3], {
        dtype: 'float32',
        device: 'cpu',
        requires_grad: true
      });
      expect(t.requires_grad).toBe(true);
      expect(t.dtype).toBe('float32');
      expectDevice(t, 'cpu');
    });
  });

  describe('With Different Dtypes on CPU', () => {
    it('should work with float32 on CPU', () => {
      const t = torch.tensor([1, 2, 3], { dtype: 'float32', device: 'cpu' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'cpu');
    });

    it('should work with float64 on CPU', () => {
      const t = torch.tensor([1, 2, 3], { dtype: 'float64', device: 'cpu' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'cpu');
    });
  });

  describe('After CPU Operations', () => {
    it('should preserve requires_grad after CPU reshape', () => {
      const t = torch.tensor([1, 2, 3, 4, 5, 6], {
        device: 'cpu',
        requires_grad: true
      });
      const reshaped = t.reshape([2, 3]);
      expect(reshaped.requires_grad).toBe(true);
      expectDevice(reshaped, 'cpu');
    });

    it('should preserve requires_grad after CPU transpose', () => {
      const t = torch.ones([2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      const transposed = t.transpose(0, 1);
      expect(transposed.requires_grad).toBe(true);
      expectDevice(transposed, 'cpu');
    });

    it('should preserve requires_grad after CPU arithmetic', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      const result = t.add(5);
      expect(result.requires_grad).toBe(true);
      expectDevice(result, 'cpu');
    });

    it('should propagate requires_grad in CPU operations', () => {
      const a = torch.tensor([1, 2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      const b = torch.tensor([4, 5, 6], {
        device: 'cpu',
        requires_grad: false
      });
      const result = a.add(b);
      expect(result.requires_grad).toBe(true);
      expectDevice(result, 'cpu');
    });
  });

  describe('With CPU Shape Operations', () => {
    it('should work with flatten on CPU', () => {
      const t = torch.ones([2, 3, 4], {
        device: 'cpu',
        requires_grad: true
      });
      const flattened = t.flatten();
      expect(flattened.requires_grad).toBe(true);
      expectDevice(flattened, 'cpu');
    });

    it('should work with unsqueeze on CPU', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      const unsqueezed = t.unsqueeze(0);
      expect(unsqueezed.requires_grad).toBe(true);
      expectDevice(unsqueezed, 'cpu');
    });

    it('should work with squeeze on CPU', () => {
      const t = torch.ones([1, 3, 1], {
        device: 'cpu',
        requires_grad: true
      });
      const squeezed = t.squeeze();
      expect(squeezed.requires_grad).toBe(true);
      expectDevice(squeezed, 'cpu');
    });
  });
});
