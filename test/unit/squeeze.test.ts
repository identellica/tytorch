import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Unit: squeeze', () => {
  describe('Squeeze All Dimensions', () => {
    it('should squeeze all singleton dimensions', () => {
      const a = torch.ones([1, 3, 1, 4]);
      const result = a.squeeze();

      expect(result.shape).toEqual([3, 4]);
    });

    it('should squeeze 1D tensor with size 1 to scalar-like', () => {
      const a = torch.tensor([42]).reshape([1]);
      const result = a.squeeze();

      expect(result.shape).toEqual([]);
      expect(result.toArray()).toEqual([42]);
    });

    it('should leave tensor unchanged if no singleton dimensions', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.squeeze();

      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should squeeze multiple singleton dimensions', () => {
      const a = torch.ones([1, 1, 3, 1, 4, 1]);
      const result = a.squeeze();

      expect(result.shape).toEqual([3, 4]);
    });

    it('should handle tensor with all singleton dimensions', () => {
      const a = torch.ones([1, 1, 1, 1]);
      const result = a.squeeze();

      expect(result.shape).toEqual([]);
    });
  });

  describe('Squeeze Specific Dimension', () => {
    it('should squeeze specific singleton dimension at position 0', () => {
      const a = torch.ones([1, 3, 4]);
      const result = a.squeeze(0);

      expect(result.shape).toEqual([3, 4]);
    });

    it('should squeeze specific singleton dimension at position 1', () => {
      const a = torch.ones([2, 1, 4]);
      const result = a.squeeze(1);

      expect(result.shape).toEqual([2, 4]);
    });

    it('should squeeze specific singleton dimension at position 2', () => {
      const a = torch.ones([2, 3, 1]);
      const result = a.squeeze(2);

      expect(result.shape).toEqual([2, 3]);
    });

    it('should not squeeze non-singleton dimension', () => {
      const a = torch.ones([2, 3, 4]);
      const result = a.squeeze(1);

      // PyTorch doesn't error but leaves shape unchanged if dimension is not 1
      expect(result.shape).toEqual([2, 3, 4]);
    });

    it('should squeeze only specified dimension among multiple singletons', () => {
      const a = torch.ones([1, 3, 1, 4]);
      const result = a.squeeze(0);

      expect(result.shape).toEqual([3, 1, 4]);
    });
  });

  describe('Negative Indexing', () => {
    it('should squeeze with negative index -1', () => {
      const a = torch.ones([2, 3, 1]);
      const result = a.squeeze(-1);

      expect(result.shape).toEqual([2, 3]);
    });

    it('should squeeze with negative index -2', () => {
      const a = torch.ones([2, 1, 4]);
      const result = a.squeeze(-2);

      expect(result.shape).toEqual([2, 4]);
    });

    it('should squeeze with negative index -3', () => {
      const a = torch.ones([1, 3, 4]);
      const result = a.squeeze(-3);

      expect(result.shape).toEqual([3, 4]);
    });
  });

  describe('Data Integrity', () => {
    it('should preserve values after squeezing', () => {
      const a = torch.tensor([10, 20, 30, 40]).reshape([1, 4]);
      const result = a.squeeze();

      expect(result.toArray()).toEqual([10, 20, 30, 40]);
    });

    it('should preserve negative values', () => {
      const a = torch.tensor([-1, -2, -3, -4]).reshape([1, 2, 2]);
      const result = a.squeeze();

      expect(result.toArray()).toEqual([-1, -2, -3, -4]);
    });

    it('should preserve decimal values', () => {
      const a = torch.tensor([1.5, 2.5, 3.5, 4.5]).reshape([1, 4, 1]);
      const result = a.squeeze();

      expect(result.toArray()).toEqual([1.5, 2.5, 3.5, 4.5]);
    });

    it('should preserve zeros', () => {
      const a = torch.zeros([1, 6, 1]);
      const result = a.squeeze();

      expect(result.toArray()).toEqual([0, 0, 0, 0, 0, 0]);
    });
  });

  describe('Common Use Cases', () => {
    it('should remove batch dimension from single sample', () => {
      // Common: convert [1, features] to [features]
      const batched = torch.tensor([1, 2, 3, 4, 5]).reshape([1, 5]);
      const sample = batched.squeeze(0);

      expect(sample.shape).toEqual([5]);
    });

    it('should remove channel dimension from grayscale', () => {
      // Common: convert [1, H, W] to [H, W]
      const withChannel = torch.ones([1, 28, 28]);
      const image = withChannel.squeeze(0);

      expect(image.shape).toEqual([28, 28]);
    });

    it('should convert column vector to 1D', () => {
      const column = torch.tensor([1, 2, 3, 4]).reshape([4, 1]);
      const vector = column.squeeze(1);

      expect(vector.shape).toEqual([4]);
    });

    it('should clean up output from model inference', () => {
      // Common: model output [1, num_classes] -> [num_classes]
      const modelOutput = torch.ones([1, 10]);
      const logits = modelOutput.squeeze();

      expect(logits.shape).toEqual([10]);
    });
  });

  describe('Inverse of Unsqueeze', () => {
    it('should be inverse of unsqueeze(0)', () => {
      const original = torch.tensor([1, 2, 3, 4]);
      const unsqueezed = original.unsqueeze(0);
      const result = unsqueezed.squeeze(0);

      expect(result.shape).toEqual(original.shape);
      expect(result.toArray()).toEqual(original.toArray());
    });

    it('should be inverse of unsqueeze(1)', () => {
      const original = torch.tensor([1, 2, 3, 4]);
      const unsqueezed = original.unsqueeze(1);
      const result = unsqueezed.squeeze(1);

      expect(result.shape).toEqual(original.shape);
      expect(result.toArray()).toEqual(original.toArray());
    });

    it('should be inverse of multiple unsqueezes', () => {
      const original = torch.ones([3, 4]);
      const unsqueezed = original.unsqueeze(0).unsqueeze(2);
      const result = unsqueezed.squeeze();

      expect(result.shape).toEqual(original.shape);
    });
  });

  describe('Chaining', () => {
    it('should chain squeeze with other operations', () => {
      const a = torch.tensor([1, 2, 3, 4]).reshape([1, 4]);
      const result = a.squeeze().mul(2);

      expect(result.shape).toEqual([4]);
      expect(result.toArray()).toEqual([2, 4, 6, 8]);
    });

    it('should chain multiple squeezes', () => {
      const a = torch.ones([1, 3, 1, 4]);
      const result = a.squeeze(0).squeeze(1);

      expect(result.shape).toEqual([3, 4]);
    });

    it('should chain squeeze with reshape', () => {
      const a = torch.tensor([1, 2, 3, 4, 5, 6]).reshape([1, 2, 3]);
      const result = a.squeeze().reshape([3, 2]);

      expect(result.shape).toEqual([3, 2]);
    });

    it('should chain operations before squeeze', () => {
      const a = torch.ones([1, 4]).mul(5);
      const result = a.squeeze();

      expect(result.shape).toEqual([4]);
      expect(result.toArray()).toEqual([5, 5, 5, 5]);
    });
  });

  describe('Edge Cases', () => {
    it('should handle scalar-like tensor (shape [])', () => {
      const a = torch.tensor([42]).reshape([1]);
      const result = a.squeeze();

      expect(result.shape).toEqual([]);
      expect(result.toArray()).toEqual([42]);
    });

    it('should handle tensor with no change needed', () => {
      const a = torch.ones([3, 4, 5]);
      const result = a.squeeze();

      expect(result.shape).toEqual([3, 4, 5]);
    });

    it('should work with large tensors', () => {
      const a = torch.ones([1, 100]);
      const result = a.squeeze();

      expect(result.shape).toEqual([100]);
    });

    it('should handle squeezing after unsqueezing multiple times', () => {
      const a = torch.tensor([1, 2, 3]);
      const b = a.unsqueeze(0).unsqueeze(0).unsqueeze(-1);
      const result = b.squeeze();

      expect(result.shape).toEqual([3]);
    });
  });
});
