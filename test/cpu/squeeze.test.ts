import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: squeeze', () => {
  describe('Squeeze All Dimensions', () => {
    it('should squeeze all singleton dimensions on CPU', () => {
      const a = torch.ones([1, 3, 1, 4], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 4]);
    });

    it('should leave tensor unchanged if no singleton dimensions', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should squeeze multiple singleton dimensions', () => {
      const a = torch.ones([1, 1, 3, 1, 4, 1], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 4]);
    });

    it('should handle tensor with all singleton dimensions', () => {
      const a = torch.ones([1, 1, 1, 1], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([]);
    });
  });

  describe('Squeeze Specific Dimension', () => {
    it('should squeeze specific singleton dimension at position 0', () => {
      const a = torch.ones([1, 3, 4], { device: 'cpu' });
      const result = a.squeeze(0);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 4]);
    });

    it('should squeeze specific singleton dimension at position 1', () => {
      const a = torch.ones([2, 1, 4], { device: 'cpu' });
      const result = a.squeeze(1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 4]);
    });

    it('should squeeze specific singleton dimension at position 2', () => {
      const a = torch.ones([2, 3, 1], { device: 'cpu' });
      const result = a.squeeze(2);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3]);
    });

    it('should not squeeze non-singleton dimension', () => {
      const a = torch.ones([2, 3, 4], { device: 'cpu' });
      const result = a.squeeze(1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should squeeze only specified dimension among multiple singletons', () => {
      const a = torch.ones([1, 3, 1, 4], { device: 'cpu' });
      const result = a.squeeze(0);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 1, 4]);
    });
  });

  describe('Negative Indexing', () => {
    it('should squeeze with negative index -1', () => {
      const a = torch.ones([2, 3, 1], { device: 'cpu' });
      const result = a.squeeze(-1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 3]);
    });

    it('should squeeze with negative index -2', () => {
      const a = torch.ones([2, 1, 4], { device: 'cpu' });
      const result = a.squeeze(-2);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([2, 4]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after squeezing', () => {
      const a = torch.tensor([10, 20, 30, 40], { device: 'cpu' }).reshape([1, 4]);
      const result = a.squeeze();

      expectTensorValues(result, [10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4], { device: 'cpu' }).reshape([1, 2, 2]);
      const result = a.squeeze();

      expectTensorValues(result, [-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5], { device: 'cpu' }).reshape([1, 4, 1]);
      const result = a.squeeze();

      expectTensorValues(result, [1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([1, 6, 1], { device: 'cpu' });
      const result = a.squeeze();

      expectTensorValues(result, [0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Common Use Cases', () => {
    it('should remove batch dimension from single sample', () => {
      const batched = torch.tensor([1, 2, 3, 4, 5], { device: 'cpu' }).reshape([1, 5]);
      const sample = batched.squeeze(0);

      expectDevice(sample, 'cpu');
      expect(sample.shape).toEqual([5]);
    });

    it('should remove channel dimension from grayscale', () => {
      const withChannel = torch.ones([1, 28, 28], { device: 'cpu' });
      const image = withChannel.squeeze(0);

      expectDevice(image, 'cpu');
      expect(image.shape).toEqual([28, 28]);
    });

    it('should convert column vector to 1D', () => {
      const column = torch.tensor([1, 2, 3, 4], { device: 'cpu' }).reshape([4, 1]);
      const vector = column.squeeze(1);

      expectDevice(vector, 'cpu');
      expect(vector.shape).toEqual([4]);
    });
  });

  describe('After CPU Operations', () => {
    it('should squeeze after CPU arithmetic', () => {
      const a = torch.ones([1, 4], { device: 'cpu' }).mul(5);
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([4]);
      expectTensorValues(result, [5, 5, 5, 5]);
    });

    it('should squeeze after chained operations', () => {
      const a = torch.ones([1, 3], { device: 'cpu' }).mul(2).add(3);
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [5, 5, 5]);
    });
  });

  describe('Inverse of Unsqueeze', () => {
    it('should be inverse of unsqueeze(0)', () => {
      const original = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const unsqueezed = original.unsqueeze(0);
      const result = unsqueezed.squeeze(0);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual(original.shape);
      expectTensorValues(result, [1, 2, 3, 4]);
    });

    it('should be inverse of unsqueeze(1)', () => {
      const original = torch.tensor([1, 2, 3, 4], { device: 'cpu' });
      const unsqueezed = original.unsqueeze(1);
      const result = unsqueezed.squeeze(1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual(original.shape);
      expectTensorValues(result, [1, 2, 3, 4]);
    });
  });

  describe('Chaining', () => {
    it('should chain squeeze with CPU operations', () => {
      const a = torch.tensor([1, 2, 3, 4], { device: 'cpu' }).reshape([1, 4]);
      const result = a.squeeze().mul(2);

      expectDevice(result, 'cpu');
      expectTensorValues(result, [2, 4, 6, 8]);
    });

    it('should chain multiple squeezes', () => {
      const a = torch.ones([1, 3, 1, 4], { device: 'cpu' });
      const result = a.squeeze(0).squeeze(1);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 4]);
    });

    it('should chain squeeze with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6], { device: 'cpu' }).reshape([1, 2, 3]);
      const result = a.squeeze().reshape([3, 2]);

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 2]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle tensor with no change needed', () => {
      const a = torch.ones([3, 4, 5], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([3, 4, 5]);
    });

    it('should work with large tensors', () => {
      const a = torch.ones([1, 100], { device: 'cpu' });
      const result = a.squeeze();

      expectDevice(result, 'cpu');
      expect(result.shape).toEqual([100]);
    });
  });
});
