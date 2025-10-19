import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectDevice } from '../helpers/assertions.js';

describe('CPU: relu', () => {
  describe('CPU ReLU Operations', () => {
    it('should apply ReLU on CPU tensors', () => {
      const x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], { device: 'cpu' });
      const y = x.relu();

      expectDevice(y, 'cpu');
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 1.0, 2.0]);
    });

    it('should preserve CPU device through ReLU', () => {
      const x = torch.tensor([1.0, -1.0], { device: 'cpu' });
      const y = x.relu();

      expectDevice(x, 'cpu');
      expectDevice(y, 'cpu');
    });
  });

  describe('CPU ReLU with Gradients', () => {
    it('should compute gradients on CPU', () => {
      const x = torch.tensor([2.0, -3.0], { device: 'cpu', requires_grad: true });
      const y = x.relu();
      const z = y.sum();

      z.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      expect(x.grad!.toArray()).toEqual([1.0, 0.0]);
    });

    it('should work in multi-layer computation on CPU', () => {
      const x = torch.tensor([1.0, -2.0, 3.0], { device: 'cpu', requires_grad: true });
      const h1 = x.mul(2);      // [2, -4, 6]
      const h2 = h1.relu();     // [2, 0, 6]
      const h3 = h2.add(1);     // [3, 1, 7]
      const loss = h3.sum();    // 11

      loss.backward();

      expect(x.grad).not.toBe(null);
      expectDevice(x.grad!, 'cpu');
      // Gradients: [2, 0, 2] (0 for negative input to relu)
      expect(x.grad!.toArray()).toEqual([2.0, 0.0, 2.0]);
    });
  });

  describe('CPU ReLU with Different Dtypes', () => {
    it('should work with float32 on CPU', () => {
      const x = torch.tensor([-1.0, 1.0], { device: 'cpu', dtype: 'float32' });
      const y = x.relu();

      expectDevice(y, 'cpu');
      expect(y.dtype).toBe('float32');
      expect(y.toArray()).toEqual([0.0, 1.0]);
    });

    it('should work with float64 on CPU', () => {
      const x = torch.tensor([-1.0, 1.0], { device: 'cpu', dtype: 'float64' });
      const y = x.relu();

      expectDevice(y, 'cpu');
      expect(y.dtype).toBe('float64');
      expect(y.toArray()).toEqual([0.0, 1.0]);
    });
  });

  describe('CPU ReLU with Different Shapes', () => {
    it('should work with 2D tensors on CPU', () => {
      const x = torch.ones([2, 3], { device: 'cpu' }).mul(-1);
      const y = x.relu();

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 3]);
      expect(y.toArray()).toEqual([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    });

    it('should work with 3D tensors on CPU', () => {
      const x = torch.ones([2, 2, 2], { device: 'cpu' }).mul(-2);
      const y = x.relu();

      expectDevice(y, 'cpu');
      expect(y.shape).toEqual([2, 2, 2]);
      // All zeros
      expect(y.toArray().every(v => v === 0.0)).toBe(true);
    });
  });
});
