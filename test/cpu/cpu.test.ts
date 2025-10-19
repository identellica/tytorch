import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: cpu()', () => {
  describe('Already on CPU', () => {
    it('should return tensor when already on CPU', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 1, 1, 1]);
    });

    it('should handle 1D tensor already on CPU', () => {
      const a = torch.tensor([1, 2, 3, 4, 5], { device: 'cpu' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3, 4, 5]);
    });

    it('should handle 3D tensor already on CPU', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3, 4]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values on CPU', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'cpu' });
      const result = a.cpu();

      expectTensorValues(result, [10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' });
      const result = a.cpu();

      expectTensorValues(result, [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5], { device: 'cpu' });
      const result = a.cpu();

      expectTensorValues(result, [1.5, 2.5, 3.5]);
    });
  });

  describe('Different Dtypes', () => {
    it('should handle float32 tensors', () => {
      const a = torch.ones([2, 2], { device: 'cpu', dtype: 'float32' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.dtype).toBe('float32');
    });

    it('should handle int32 tensors', () => {
      const a = torch.ones([2, 2], { device: 'cpu', dtype: 'int32' });
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expect(result.dtype).toBe('int32');
    });
  });

  describe('Chaining', () => {
    it('should chain cpu() with other methods', () => {
      const a = torch.ones([2, 2], { device: 'cpu' });
      const result = a.cpu().add(5);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [6, 6, 6, 6]);
    });

    it('should chain operations before cpu()', () => {
      const a = torch.ones([3], { device: 'cpu' }).mul(2).add(3);
      const result = a.cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5]);
    });
  });
});
