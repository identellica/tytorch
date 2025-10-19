import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: reshape', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS reshape tests');
    }
  });

  describe('Basic Reshaping', () => {
    it('should reshape 1D to 2D on MPS', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' });
      const result = a.reshape([2, 3]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 3]);
      expectTensorValues(result.cpu(), [1, 2, 3, 4, 5, 6]);
    });

    it('should reshape 2D to 1D (flatten)', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.reshape([6]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6]);
      expectTensorValues(result.cpu(), [1, 1, 1, 1, 1, 1]);
    });

    it('should reshape 2D to different 2D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], { device: 'mps' });
      const b = a.reshape([3, 4]);
      const result = b.reshape([6, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6, 2]);
    });

    it('should reshape 3D to 2D', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.reshape([6, 4]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([6, 4]);
    });

    it('should reshape 1D to 3D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'mps' });
      const result = a.reshape([2, 2, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 2, 2]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after reshaping', () => {
      const a = torch.tensor([10, 20, 30, 40, 50, 60], { device: 'mps' });
      const result = a.reshape([2, 3]);

      expectTensorValues(result.cpu(), [10, 20, 30, 40, 50, 60]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' });
      const result = a.reshape([2, 2]);

      expectTensorValues(result.cpu(), [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' });
      const result = a.reshape([2, 2]);

      expectTensorValues(result.cpu(), [1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6], { device: 'mps' });
      const result = a.reshape([2, 3]);

      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('After MPS Operations', () => {
    it('should reshape after MPS arithmetic', () => {
      const a = torch.ones([4], { device: 'mps' }).mul(5);
      const result = a.reshape([2, 2]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 2]);
      expectTensorValues(result.cpu(), [5, 5, 5, 5]);
    });

    it('should reshape after chained operations', () => {
      const a = torch.ones([6], { device: 'mps' }).mul(2).add(3);
      const result = a.reshape([3, 2]);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain reshape with MPS operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.reshape([2, 2]).mul(2);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [2, 4, 6, 8]);
    });

    it('should chain multiple reshapes', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'mps' });
      const result = a.reshape([2, 4]).reshape([4, 2]).reshape([8]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([8]);
    });

    it('should chain reshape with device transfer', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.mps().reshape([2, 2]).cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3, 4]);
    });
  });

  describe('Single Dimension', () => {
    it('should reshape to single row', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.reshape([1, 4]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 4]);
    });

    it('should reshape to single column', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.reshape([4, 1]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 1]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42], { device: 'mps' });
      const result = a.reshape([1, 1]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 1]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([100], { device: 'mps' });
      const result = a.reshape([10, 10]);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([10, 10]);
    });
  });
});
