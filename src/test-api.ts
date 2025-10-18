import { torch, Tensor } from './index.js';

console.log('=== TyTorch Enhanced API Test Suite ===\n');

// Test 1: Create tensor with dtype and device options
console.log('Test 1: Create tensor with device/dtype options');
const a = torch.tensor([1, 2, 3, 4], { dtype: 'float32', device: 'cpu' });
console.log('a:', a.toString());
console.log('dtype:', a.dtype);
console.log('device:', a.device);
console.log('shape:', a.shape);
console.log();

// Test 2: Scalar operations
console.log('Test 2: Scalar operations');
const b = torch.ones([2, 3]);
const c = b.add(5);  // add scalar
const d = b.mul(2);  // multiply by scalar
console.log('ones:', b.toString());
console.log('ones + 5:', c.toString());
console.log('ones * 2:', d.toString());
console.log();

// Test 3: In-place operations
console.log('Test 3: In-place operations');
const e = torch.ones([2, 2]);
console.log('before:', e.toString());
e.add_(10);  // in-place add
console.log('after add_(10):', e.toString());
e.mul_(2);   // in-place multiply
console.log('after mul_(2):', e.toString());
console.log();

// Test 4: .to() method for device conversion
console.log('Test 4: .to() method');
const f = torch.randn([2, 3]);
console.log('original device:', f.device);
console.log('original dtype:', f.dtype);

// Convert dtype
const f_double = f.to({ dtype: 'float64' });
console.log('after .to({dtype: "float64"}):', f_double.dtype);
console.log();

// Test 5: Dtype shortcuts
console.log('Test 5: Dtype shortcuts');
const g = torch.tensor([1.5, 2.7, 3.9]);
console.log('original:', g.toString());
console.log('dtype:', g.dtype);

const g_int = g.int();
console.log('after .int():', g_int.toString());
console.log('dtype:', g_int.dtype);

const g_double = g.double();
console.log('after .double():', g_double.toString());
console.log('dtype:', g_double.dtype);
console.log();

// Test 6: Functional API with scalars
console.log('Test 6: Functional API');
const h = torch.ones([3, 3]);
const i = torch.add(h, 5);
const j = torch.mul(i, 2);
console.log('ones:', h.toString());
console.log('torch.add(ones, 5):', i.toString());
console.log('torch.mul(result, 2):', j.toString());
console.log();

// Test 7: Method chaining
console.log('Test 7: Method chaining');
const k = torch.randn([2, 3])
  .add(1)
  .mul(2)
  .float();
console.log('chained operations:', k.toString());
console.log('dtype:', k.dtype);
console.log();

// Test 8: Constructor with options
console.log('Test 8: Tensor constructor with options');
const l = new Tensor([10, 20, 30], { dtype: 'int32' });
console.log('Tensor with int32:', l.toString());
console.log('dtype:', l.dtype);
console.log('toArray:', l.toArray());
console.log();

// Test 9: Factory functions with options
console.log('Test 9: Factory functions with options');
const m = torch.zeros([2, 2], { dtype: 'float64' });
console.log('zeros with float64:', m.toString());
console.log('dtype:', m.dtype);
console.log();

// Test 10: MPS check (will work on M1/M2/M3 Macs)
console.log('Test 10: MPS availability check');
try {
  const mps_tensor = torch.ones([2, 2]).mps();
  console.log('MPS is available!');
  console.log('device:', mps_tensor.device);
  console.log('tensor:', mps_tensor.toString());

  // Test MPS computation
  const mps_a = torch.ones([2, 2]).mps();
  const mps_b = torch.ones([2, 2]).mps();
  const mps_c = mps_a.add(mps_b);
  console.log('MPS computation result:', mps_c.toString());
  console.log('back to CPU:', mps_c.cpu().toArray());
} catch (e) {
  console.log('MPS not available on this system');
}
console.log();

console.log('=== All enhanced API tests completed! ===');
