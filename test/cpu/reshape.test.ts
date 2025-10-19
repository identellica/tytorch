import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: reshape', () => {
  describe('Basic Reshaping', () => {
    it('should reshape 1D to 2D on CPU', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' });
      const result = a.reshape([2, 3]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3]);
      expectTensorValues(result, [1, 2, 3, 4, 5, 6]);
    });

    it('should reshape 2D to 1D (flatten)', () => {
      const a = torch.ones([2, 3], { device: 'cpu' });
      const result = a.reshape([6]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([6]);
      expectTensorValues(result, [1, 1, 1, 1, 1, 1]);
    });

    it('should reshape 2D to different 2D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], { device: 'cpu' });
      const b = a.reshape([3, 4]);
      const result = b.reshape([6, 2]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([6, 2]);
    });

    it('should reshape 3D to 2D', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.reshape([6, 4]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([6, 4]);
    });

    it('should reshape 1D to 3D', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'cpu' });
      const result = a.reshape([2, 2, 2]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 2, 2]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after reshaping', () => {
      const a = torch.tensor([10, 20, 30, 40, 50, 60], { device: 'cpu' });
      const result = a.reshape([2, 3]);

      expectTensorValues(result, [10, 20, 30, 40, 50, 60]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' });
      const result = a.reshape([2, 2]);

      expectTensorValues(result, [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'cpu' });
      const result = a.reshape([2, 2]);

      expectTensorValues(result, [1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6], { device: 'cpu' });
      const result = a.reshape([2, 3]);

      expectTensorValues(result, [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('After CPU Operations', () => {
    it('should reshape after CPU arithmetic', () => {
      const a = torch.ones([4], { device: 'cpu' }).mul(5);
      const result = a.reshape([2, 2]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 2]);
      expectTensorValues(result, [5, 5, 5, 5]);
    });

    it('should reshape after chained operations', () => {
      const a = torch.ones([6], { device: 'cpu' }).mul(2).add(3);
      const result = a.reshape([3, 2]);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5, 5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain reshape with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.reshape([2, 2]).mul(2);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [2, 4, 6, 8]);
    });

    it('should chain multiple reshapes', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], { device: 'cpu' });
      const result = a.reshape([2, 4]).reshape([4, 2]).reshape([8]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([8]);
    });
  });

  describe('Single Dimension', () => {
    it('should reshape to single row', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.reshape([1, 4]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([1, 4]);
    });

    it('should reshape to single column', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.reshape([4, 1]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([4, 1]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42], { device: 'cpu' });
      const result = a.reshape([1, 1]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([1, 1]);
    });

    it('should handle large tensors', () => {
      const a = torch.ones([100], { device: 'cpu' });
      const result = a.reshape([10, 10]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([10, 10]);
    });
  });
});
