import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Dtype Conversion', () => {
  it('should convert to float32', () => {
    const t = torch.tensor([1, 2, 3]).float();
    expect(t.dtype).toBe('float32');
  });

  it('should convert to float64', () => {
    const t = torch.tensor([1, 2, 3]).double();
    expect(t.dtype).toBe('float64');
  });

  it('should convert to int32', () => {
    const t = torch.tensor([1.5, 2.7, 3.9]).int();
    expect(t.dtype).toBe('int32');
    expect(t.toArray()).toEqual([1, 2, 3]);
  });

  it('should convert to int64', () => {
    const t = torch.tensor([1, 2, 3]).long();
    expect(t.dtype).toBe('int64');
  });

  it('should use .to() for dtype conversion', () => {
    const t = torch.ones([2, 2]);
    const t_double = t.to({ dtype: 'float64' });
    expect(t.dtype).toBe('float32'); // original unchanged
    expect(t_double.dtype).toBe('float64');
  });

  it('should support dtype aliases', () => {
    const t1 = torch.tensor([1, 2, 3], { dtype: 'f32' });
    expect(t1.dtype).toBe('float32');

    const t2 = torch.tensor([1, 2, 3], { dtype: 'f64' });
    expect(t2.dtype).toBe('float64');

    const t3 = torch.tensor([1, 2, 3], { dtype: 'i32' });
    expect(t3.dtype).toBe('int32');

    const t4 = torch.tensor([1, 2, 3], { dtype: 'i64' });
    expect(t4.dtype).toBe('int64');
  });
});

describe('Factory Functions with Dtype', () => {
  it('should create zeros with specific dtype', () => {
    const t = torch.zeros([2, 2], { dtype: 'float64' });
    expect(t.dtype).toBe('float64');
  });

  it('should create ones with specific dtype', () => {
    const t = torch.ones([2, 2], { dtype: 'int32' });
    expect(t.dtype).toBe('int32');
  });

  it('should create randn with specific dtype', () => {
    const t = torch.randn([2, 2], { dtype: 'float64' });
    expect(t.dtype).toBe('float64');
  });
});
