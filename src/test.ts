import { torch, Tensor } from './index.js';

console.log('=== TyTorch Test Suite ===\n');

// Test 1: Create zeros tensor
console.log('Test 1: Create zeros tensor');
const zeros = torch.zeros([2, 3]);
console.log('Shape:', zeros.shape);
console.log('Dtype:', zeros.dtype);
console.log('Device:', zeros.device);
console.log('Values:', zeros.toString());
console.log();

// Test 2: Create ones tensor
console.log('Test 2: Create ones tensor');
const ones = torch.ones([2, 3]);
console.log('Shape:', ones.shape);
console.log('Values:', ones.toString());
console.log();

// Test 3: Create random tensor
console.log('Test 3: Create random tensor');
const rand = torch.randn([2, 3]);
console.log('Shape:', rand.shape);
console.log('Values:', rand.toString());
console.log();

// Test 4: Add tensors (method form)
console.log('Test 4: Add tensors (method form)');
const a = torch.ones([2, 2]);
const b = torch.ones([2, 2]);
const c = a.add(b);
console.log('a:', a.toString());
console.log('b:', b.toString());
console.log('a + b:', c.toString());
console.log();

// Test 5: Add tensors (functional form)
console.log('Test 5: Add tensors (functional form)');
const d = torch.add(a, b);
console.log('torch.add(a, b):', d.toString());
console.log();

// Test 6: Other operations
console.log('Test 6: Other operations');
const x = torch.ones([3, 3]);
const y = torch.ones([3, 3]);
console.log('x - y:', x.sub(y).toString());
console.log('x * y:', x.mul(y).toString());
console.log();

// Test 7: Matrix multiplication
console.log('Test 7: Matrix multiplication');
const m1 = torch.ones([2, 3]);
const m2 = torch.ones([3, 2]);
const m3 = m1.matmul(m2);
console.log('m1 shape:', m1.shape);
console.log('m2 shape:', m2.shape);
console.log('m1 @ m2 shape:', m3.shape);
console.log('m1 @ m2:', m3.toString());
console.log();

// Test 8: Sum and mean
console.log('Test 8: Sum and mean');
const values = torch.ones([2, 3]);
console.log('tensor:', values.toString());
console.log('sum:', values.sum().toString());
console.log('mean:', values.mean().toString());
console.log();

// Test 9: Create tensor from array
console.log('Test 9: Create tensor from array');
const arr = torch.tensor([1, 2, 3, 4, 5]);
console.log('array:', arr.toString());
console.log('shape:', arr.shape);
console.log('toArray:', arr.toArray());
console.log();

console.log('=== All tests completed! ===');
