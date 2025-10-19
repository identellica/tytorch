import { describe, it, expect } from 'vitest';
import { torch, Tensor } from '../../src/index.js';

describe('Tensor Creation', () => {
  it('should create zeros tensor', () => {
    const zeros = torch.zeros([2, 3]);
    expect(zeros.shape).toEqual([2, 3]);
    expect(zeros.dtype).toBe('float32');
    expect(zeros.device).toBe('cpu');
  });

  it('should create ones tensor', () => {
    const ones = torch.ones([2, 3]);
    expect(ones.shape).toEqual([2, 3]);
    const arr = ones.toArray();
    expect(arr).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it('should create random tensor', () => {
    const rand = torch.randn([2, 3]);
    expect(rand.shape).toEqual([2, 3]);
    expect(rand.dtype).toBe('float32');
  });

  it('should create tensor from array', () => {
    const arr = torch.tensor([1, 2, 3, 4, 5]);
    expect(arr.shape).toEqual([5]);
    expect(arr.toArray()).toEqual([1, 2, 3, 4, 5]);
  });

  it('should create tensor with dtype option', () => {
    const t = torch.tensor([1, 2, 3], { dtype: 'int32' });
    expect(t.dtype).toBe('int32');
    expect(t.toArray()).toEqual([1, 2, 3]);
  });

  it('should create tensor with Tensor constructor', () => {
    const t = new Tensor([10, 20, 30], { dtype: 'int32' });
    expect(t.dtype).toBe('int32');
    expect(t.shape).toEqual([3]);
    expect(t.toArray()).toEqual([10, 20, 30]);
  });
});

describe('Tensor Arithmetic - Tensor Operations', () => {
  it('should add two tensors (method form)', () => {
    const a = torch.ones([2, 2]);
    const b = torch.ones([2, 2]);
    const c = a.add(b);
    expect(c.toArray()).toEqual([2, 2, 2, 2]);
  });

  it('should add two tensors (functional form)', () => {
    const a = torch.ones([2, 2]);
    const b = torch.ones([2, 2]);
    const c = torch.add(a, b);
    expect(c.toArray()).toEqual([2, 2, 2, 2]);
  });

  it('should subtract two tensors', () => {
    const a = torch.ones([3, 3]);
    const b = torch.ones([3, 3]);
    const c = a.sub(b);
    expect(c.toArray()).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  });

  it('should multiply two tensors element-wise', () => {
    const a = torch.ones([3, 3]);
    const b = torch.ones([3, 3]);
    const c = a.mul(b);
    expect(c.toArray()).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1]);
  });

  it('should divide two tensors element-wise', () => {
    const a = torch.ones([2, 2]);
    const b = torch.ones([2, 2]);
    const c = a.div(b);
    expect(c.toArray()).toEqual([1, 1, 1, 1]);
  });
});

describe('Tensor Arithmetic - Scalar Operations', () => {
  it('should add scalar to tensor', () => {
    const a = torch.ones([2, 3]);
    const b = a.add(5);
    expect(b.toArray()).toEqual([6, 6, 6, 6, 6, 6]);
  });

  it('should multiply tensor by scalar', () => {
    const a = torch.ones([2, 3]);
    const b = a.mul(2);
    expect(b.toArray()).toEqual([2, 2, 2, 2, 2, 2]);
  });

  it('should subtract scalar from tensor', () => {
    const a = torch.ones([2, 2]);
    const b = a.sub(0.5);
    expect(b.toArray()).toEqual([0.5, 0.5, 0.5, 0.5]);
  });

  it('should divide tensor by scalar', () => {
    const a = torch.ones([2, 2]);
    const b = a.div(2);
    expect(b.toArray()).toEqual([0.5, 0.5, 0.5, 0.5]);
  });
});

describe('In-place Operations', () => {
  it('should add in-place', () => {
    const a = torch.ones([2, 2]);
    const result = a.add_(10);
    expect(result).toBe(a); // Should return same object
    expect(a.toArray()).toEqual([11, 11, 11, 11]);
  });

  it('should multiply in-place', () => {
    const a = torch.ones([2, 2]);
    a.add_(10);
    a.mul_(2);
    expect(a.toArray()).toEqual([22, 22, 22, 22]);
  });

  it('should subtract in-place with scalar', () => {
    const a = torch.ones([2, 2]);
    a.sub_(0.5);
    expect(a.toArray()).toEqual([0.5, 0.5, 0.5, 0.5]);
  });

  it('should divide in-place with scalar', () => {
    const a = torch.tensor([4, 8, 12, 16]);
    a.div_(2);
    expect(a.toArray()).toEqual([2, 4, 6, 8]);
  });
});

describe('Matrix Operations', () => {
  it('should perform matrix multiplication', () => {
    const m1 = torch.ones([2, 3]);
    const m2 = torch.ones([3, 2]);
    const m3 = m1.matmul(m2);
    expect(m3.shape).toEqual([2, 2]);
    expect(m3.toArray()).toEqual([3, 3, 3, 3]);
  });

  it('should perform matmul with functional API', () => {
    const a = torch.ones([2, 3]);
    const b = torch.ones([3, 2]);
    const c = torch.matmul(a, b);
    expect(c.shape).toEqual([2, 2]);
    expect(c.toArray()).toEqual([3, 3, 3, 3]);
  });
});

describe('Reduction Operations', () => {
  it('should compute sum', () => {
    const values = torch.ones([2, 3]);
    const sum = values.sum();
    expect(sum.toArray()).toEqual([6]);
  });

  it('should compute mean', () => {
    const values = torch.ones([2, 3]);
    const mean = values.mean();
    expect(mean.toArray()).toEqual([1]);
  });
});

describe('Tensor Properties', () => {
  it('should get shape', () => {
    const t = torch.zeros([2, 3, 4]);
    expect(t.shape).toEqual([2, 3, 4]);
  });

  it('should get dtype', () => {
    const t = torch.zeros([2, 2]);
    expect(t.dtype).toBe('float32');
  });

  it('should get device', () => {
    const t = torch.zeros([2, 2]);
    expect(t.device).toBe('cpu');
  });
});

describe('Method Chaining', () => {
  it('should chain operations', () => {
    const result = torch.ones([2, 2])
      .add(5)
      .mul(2)
      .sub(2);
    expect(result.toArray()).toEqual([10, 10, 10, 10]);
  });

  it('should chain with dtype conversion', () => {
    const result = torch.tensor([1.5, 2.7, 3.9])
      .add(0.5)
      .int();
    expect(result.dtype).toBe('int32');
    expect(result.toArray()).toEqual([2, 3, 4]);
  });
});
