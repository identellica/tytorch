import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: requires_grad', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS requires_grad tests');
    }
  });

  describe('Default Behavior', () => {
    it('should default to false for new tensors on MPS', () => {
      const t = torch.tensor([1, 2, 3], { device: 'mps' });
      expect(t.requires_grad).toBe(false);
      expectDevice(t, 'mps');
    });

    it('should default to false for zeros on MPS', () => {
      const t = torch.zeros([2, 3], { device: 'mps' });
      expect(t.requires_grad).toBe(false);
      expectDevice(t, 'mps');
    });
  });

  describe('Setting via Property', () => {
    it('should set requires_grad to true on MPS', () => {
      const t = torch.tensor([1, 2, 3], { device: 'mps' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'mps');
    });

    it('should toggle requires_grad on MPS', () => {
      const t = torch.tensor([1, 2, 3], { device: 'mps' });
      expect(t.requires_grad).toBe(false);

      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);

      t.requires_grad = false;
      expect(t.requires_grad).toBe(false);
    });
  });

  describe('Setting via Constructor', () => {
    it('should set requires_grad to true in constructor on MPS', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'mps',
        requires_grad: true
      });
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'mps');
    });

    it('should set requires_grad with other MPS options', () => {
      const t = torch.tensor([1, 2, 3], {
        dtype: 'float32',
        device: 'mps',
        requires_grad: true
      });
      expect(t.requires_grad).toBe(true);
      expect(t.dtype).toBe('float32');
      expectDevice(t, 'mps');
    });
  });

  describe('With Different Dtypes on MPS', () => {
    it('should work with float32 on MPS', () => {
      const t = torch.tensor([1, 2, 3], { dtype: 'float32', device: 'mps' });
      t.requires_grad = true;
      expect(t.requires_grad).toBe(true);
      expectDevice(t, 'mps');
    });

    // Note: PyTorch only supports requires_grad for floating point tensors
    // Integer tensors cannot have gradients, regardless of device
  });

  describe('After MPS Operations', () => {
    it('should preserve requires_grad after MPS reshape', () => {
      const t = torch.tensor([1, 2, 3, 4, 5, 6], {
        device: 'mps',
        requires_grad: true
      });
      const reshaped = t.reshape([2, 3]);
      expect(reshaped.requires_grad).toBe(true);
      expectDevice(reshaped, 'mps');
    });

    it('should preserve requires_grad after MPS transpose', () => {
      const t = torch.ones([2, 3], {
        device: 'mps',
        requires_grad: true
      });
      const transposed = t.transpose(0, 1);
      expect(transposed.requires_grad).toBe(true);
      expectDevice(transposed, 'mps');
    });

    it('should preserve requires_grad after MPS arithmetic', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'mps',
        requires_grad: true
      });
      const result = t.add(5);
      expect(result.requires_grad).toBe(true);
      expectDevice(result, 'mps');
    });

    it('should propagate requires_grad in MPS operations', () => {
      const a = torch.tensor([1, 2, 3], {
        device: 'mps',
        requires_grad: true
      });
      const b = torch.tensor([4, 5, 6], {
        device: 'mps',
        requires_grad: false
      });
      const result = a.add(b);
      expect(result.requires_grad).toBe(true);
      expectDevice(result, 'mps');
    });
  });

  describe('With MPS Shape Operations', () => {
    it('should work with flatten on MPS', () => {
      const t = torch.ones([2, 3, 4], {
        device: 'mps',
        requires_grad: true
      });
      const flattened = t.flatten();
      expect(flattened.requires_grad).toBe(true);
      expectDevice(flattened, 'mps');
    });

    it('should work with unsqueeze on MPS', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'mps',
        requires_grad: true
      });
      const unsqueezed = t.unsqueeze(0);
      expect(unsqueezed.requires_grad).toBe(true);
      expectDevice(unsqueezed, 'mps');
    });

    it('should work with squeeze on MPS', () => {
      const t = torch.ones([1, 3, 1], {
        device: 'mps',
        requires_grad: true
      });
      const squeezed = t.squeeze();
      expect(squeezed.requires_grad).toBe(true);
      expectDevice(squeezed, 'mps');
    });
  });

  describe('Device Transfer', () => {
    it('should preserve requires_grad when transferring from CPU to MPS', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'cpu',
        requires_grad: true
      });
      const mps_t = t.mps();
      expect(mps_t.requires_grad).toBe(true);
      expectDevice(mps_t, 'mps');
    });

    it('should preserve requires_grad when transferring from MPS to CPU', () => {
      const t = torch.tensor([1, 2, 3], {
        device: 'mps',
        requires_grad: true
      });
      const cpu_t = t.cpu();
      expect(cpu_t.requires_grad).toBe(true);
      expectDevice(cpu_t, 'cpu');
    });
  });
});
