import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: unsqueeze', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS unsqueeze tests');
    }
  });

  describe('Basic Unsqueezing', () => {
    it('should unsqueeze 1D tensor at position 0 on MPS', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 4]);
      expectTensorValues(result.cpu(), [1, 2, 3, 4]);
    });

    it('should unsqueeze 1D tensor at position 1', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.unsqueeze(1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([4, 1]);
      expectTensorValues(result.cpu(), [1, 2, 3, 4]);
    });

    it('should unsqueeze 2D tensor at position 0', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 2, 3]);
    });

    it('should unsqueeze 2D tensor at position 1', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.unsqueeze(1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 1, 3]);
    });

    it('should unsqueeze 2D tensor at position 2', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.unsqueeze(2);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 3, 1]);
    });

    it('should unsqueeze 3D tensor at position 0', () => {
      const a = torch.ones([2, 3, 4], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 2, 3, 4]);
    });
  });

  describe('Negative Indexing', () => {
    it('should unsqueeze with negative index -1 (last position)', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.unsqueeze(-1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([3, 1]);
    });

    it('should unsqueeze with negative index -2', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.unsqueeze(-2);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 3]);
    });

    it('should unsqueeze 2D tensor with negative index', () => {
      const a = torch.ones([2, 3], { device: 'mps' });
      const result = a.unsqueeze(-1);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([2, 3, 1]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after unsqueezing', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectTensorValues(result.cpu(), [10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'mps' });
      const result = a.unsqueeze(1);

      expectTensorValues(result.cpu(), [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectTensorValues(result.cpu(), [1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([6], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectTensorValues(result.cpu(), [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Common Use Cases', () => {
    it('should add batch dimension to single sample', () => {
      const sample = torch.tensor([1, 2, 3, 4, 5], { device: 'mps' });
      const batched = sample.unsqueeze(0);

      expectDevice(batched, 'mps');
      expect(batched.shape).toEqual([1, 5]);
    });

    it('should add channel dimension to grayscale image', () => {
      const image = torch.ones([28, 28], { device: 'mps' });
      const withChannel = image.unsqueeze(0);

      expectDevice(withChannel, 'mps');
      expect(withChannel.shape).toEqual([1, 28, 28]);
    });

    it('should convert row vector to column vector', () => {
      const row = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const column = row.unsqueeze(1);

      expectDevice(column, 'mps');
      expect(column.shape).toEqual([4, 1]);
    });
  });

  describe('After MPS Operations', () => {
    it('should unsqueeze after MPS arithmetic', () => {
      const a = torch.ones([4], { device: 'mps' }).mul(5);
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 4]);
      expectTensorValues(result.cpu(), [5, 5, 5, 5]);
    });

    it('should unsqueeze after chained operations', () => {
      const a = torch.ones([3], { device: 'mps' }).mul(2).add(3);
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [5, 5, 5]);
    });
  });

  describe('Chaining', () => {
    it('should chain unsqueeze with MPS operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      const result = a.unsqueeze(0).mul(2);

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [2, 4, 6, 8]);
    });

    it('should chain multiple unsqueezes', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.unsqueeze(0).unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 1, 3]);
    });

    it('should chain unsqueeze with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'mps' });
      const result = a.reshape([2, 3]).unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 2, 3]);
    });

    it('should chain unsqueeze with device transfer', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const result = a.mps().unsqueeze(0).cpu();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [1, 2, 3, 4]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle single element tensor', () => {
      const a = torch.tensor([42], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 1]);
    });

    it('should work with large tensors', () => {
      const a = torch.ones([100], { device: 'mps' });
      const result = a.unsqueeze(0);

      expectDevice(result, 'mps');
      expect(result.shape).toEqual([1, 100]);
    });
  });
});
