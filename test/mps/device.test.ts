import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';

describe('Device Management - CPU', () => {
  it('should create tensor on CPU by default', () => {
    const t = torch.ones([2, 2]);
    expect(t.device).toBe('cpu');
  });

  it('should move tensor to CPU', () => {
    const t = torch.ones([2, 2]);
    const t_cpu = t.cpu();
    expect(t_cpu.device).toBe('cpu');
  });

  it('should use .to() for device conversion to CPU', () => {
    const t = torch.ones([2, 2]);
    const t_cpu = t.to('cpu');
    expect(t_cpu.device).toBe('cpu');
  });
});

describe('Device Management - MPS', () => {
  it('should move tensor to MPS if available', () => {
    try {
      const t = torch.ones([2, 2]);
      const t_mps = t.mps();
      expect(t_mps.device).toBe('mps');

      // Verify computation works on MPS
      const result = t_mps.add(5);
      expect(result.device).toBe('mps');
      expect(result.cpu().toArray()).toEqual([6, 6, 6, 6]);
    } catch (e) {
      // MPS not available, skip
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should use .to() for MPS conversion', () => {
    try {
      const t = torch.ones([2, 2]).to('mps');
      expect(t.device).toBe('mps');
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should create tensor directly on MPS', () => {
    try {
      const t = torch.tensor([1, 2, 3, 4], { device: 'mps' });
      expect(t.device).toBe('mps');
      expect(t.cpu().toArray()).toEqual([1, 2, 3, 4]);
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should perform MPS computations and move back to CPU', () => {
    try {
      const a = torch.ones([2, 2]).mps();
      const b = torch.ones([2, 2]).mps();
      const c = a.add(b);

      expect(c.device).toBe('mps');

      const c_cpu = c.cpu();
      expect(c_cpu.device).toBe('cpu');
      expect(c_cpu.toArray()).toEqual([2, 2, 2, 2]);
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });
});

describe('Device and Dtype Together', () => {
  it('should set both device and dtype with .to() - using float32 for MPS', () => {
    try {
      const t = torch.ones([2, 2]);
      // MPS only supports float32, not float64
      const t_converted = t.to({ device: 'mps', dtype: 'float32' });
      expect(t_converted.device).toBe('mps');
      expect(t_converted.dtype).toBe('float32');
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should set both device and dtype in constructor', () => {
    try {
      // MPS only supports float32
      const t = torch.tensor([1, 2, 3], { device: 'mps', dtype: 'float32' });
      expect(t.device).toBe('mps');
      expect(t.dtype).toBe('float32');
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should set both device and dtype with .to(device, dtype)', () => {
    try {
      const t = torch.ones([2, 2]);
      // MPS only supports float32
      const t_converted = t.to('mps', 'float32');
      expect(t_converted.device).toBe('mps');
      expect(t_converted.dtype).toBe('float32');
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });

  it('should convert dtype on CPU then move to device', () => {
    try {
      const t = torch.ones([2, 2]).double(); // float64 on CPU
      expect(t.dtype).toBe('float64');

      // Convert back to float32 then move to MPS
      const t_mps = t.float().mps();
      expect(t_mps.device).toBe('mps');
      expect(t_mps.dtype).toBe('float32');
    } catch (e) {
      expect((e as Error).message).toContain('MPS is not available');
    }
  });
});
