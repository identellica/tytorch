import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('MPS: relu', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS relu tests');
    }
  });

  describe('MPS ReLU Operations', () => {
    it('should apply ReLU on MPS tensors', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'mps' });
      const y = x.relu();

      expectDevice(y, 'mps');
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 1.0, 2.0]);
    });

    it('should preserve MPS device through ReLU', () => {
      const x = torch.tensor([1.0, -1.0], { device: 'mps' });
      const y = x.relu();

      expectDevice(x, 'mps');
      expectDevice(y, 'mps');
    });
  });

  describe('MPS ReLU with Gradients', () => {
    it('should compute gradients on MPS', () => {
      const x = torch.tensor([2.0, -3.0], { device: 'mps', requires_grad: true });
      const y = x.relu();
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      expect(x.grad!.toArray()).toEqual([1.0, 0.0]);
    });

    it('should work in multi-layer computation on MPS', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'mps', requires_grad: true });
      const h1 = x.mul(2);      // [2, -4, 6]
      const h2 = h1.relu();     // [2, 0, 6]
      const h3 = h2.add(1);     // [3, 1, 7]
      const loss = h3.sum();    // 11

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'mps');
      // Gradients: [2, 0, 2] (0 for negative input to relu)
      expect(x.grad!.toArray()).toEqual([2.0, 0.0, 2.0]);
    });
  });

  describe('MPS ReLU with Different Dtypes', () => {
    it('should work with float32 on MPS', () => {
      const x = torch.tensor([-1.0, 1.0], { device: 'mps', dtype: 'float32' });
      const y = x.relu();

      expectDevice(y, 'mps');
      expect(y.dtype).toBe('float32');
      expect(y.toArray()).toEqual([0.0, 1.0]);
    });
  });

  describe('MPS ReLU with Different Shapes', () => {
    it('should work with 2D tensors on MPS', () => {
      const x = torch.ones([2, 3], { device: 'mps' }).mul(-1);
      const y = x.relu();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 3]);
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    });

    it('should work with 3D tensors on MPS', () => {
      const x = torch.ones([2, 2, 2], { device: 'mps' }).mul(-2);
      const y = x.relu();

      expectDevice(y, 'mps');
      expect(y.shape).toEqual([2, 2, 2]);
      // All zeros
      expect(y.toArray().every(v => v === 0.0)).toBe(true);
    });
  });

  describe('MPS Device Transfer with ReLU', () => {
    it('should work after transferring from CPU to MPS', () => {
      const x = torch.tensor([-1.0, 1.0], { device: 'cpu' });
      const x_mps = x.mps();
      const y = x_mps.relu();

      expectDevice(y, 'mps');
      expect(y.toArray()).toEqual([0.0, 1.0]);
    });

    it('should work before transferring from MPS to CPU', () => {
      const x = torch.tensor([-1.0, 1.0], { device: 'mps' });
      const y = x.relu();
      const y_cpu = y.cpu();

      expectDevice(y_cpu, 'cpu');
      expect(y_cpu.toArray()).toEqual([0.0, 1.0]);
    });
  });
});
