# TyTorch

TypeScript bindings for PyTorch via libtorch. Brings the full power of PyTorch to Node.js with complete type safety.

## Features

- Full TypeScript support with complete type definitions
- Direct bindings to libtorch (PyTorch C++ API)
- Familiar PyTorch-style API
- Support for CPU and CUDA tensors
- Zero-copy operations where possible

## Installation

```bash
npm install
```

This will build the native addon using node-gyp.

## Usage

```typescript
import { torch } from 'tytorch';

// Create tensors
const a = torch.ones([2, 3]);
const b = torch.zeros([2, 3]);
const c = torch.randn([2, 3]);

// Operations
const sum = a.add(b);
const product = a.mul(c);
const matmul = a.matmul(c.transpose());

// Functional API
const result = torch.add(a, b);

// Properties
console.log(a.shape);   // [2, 3]
console.log(a.dtype);   // 'float32'
console.log(a.device);  // 'cpu'

// Move to CUDA
if (torch.cuda.is_available()) {
  const gpu_tensor = a.cuda();
}
```

## Development

Build the native addon:
```bash
npm run build:native
```

Build TypeScript:
```bash
npm run build:ts
```

Build everything:
```bash
npm run build
```

Run tests:
```bash
npm test
```

## API

### Tensor Creation

- `torch.zeros(shape: number[]): Tensor` - Create tensor filled with zeros
- `torch.ones(shape: number[]): Tensor` - Create tensor filled with ones
- `torch.randn(shape: number[]): Tensor` - Create tensor with random normal values
- `torch.tensor(data: number[]): Tensor` - Create tensor from array

### Tensor Operations

- `tensor.add(other: Tensor): Tensor` - Element-wise addition
- `tensor.sub(other: Tensor): Tensor` - Element-wise subtraction
- `tensor.mul(other: Tensor): Tensor` - Element-wise multiplication
- `tensor.div(other: Tensor): Tensor` - Element-wise division
- `tensor.matmul(other: Tensor): Tensor` - Matrix multiplication
- `tensor.sum(): Tensor` - Sum all elements
- `tensor.mean(): Tensor` - Mean of all elements

### Tensor Properties

- `tensor.shape: number[]` - Shape of the tensor
- `tensor.dtype: string` - Data type
- `tensor.device: string` - Device (cpu/cuda)

### Device Management

- `tensor.cpu(): Tensor` - Move to CPU
- `tensor.cuda(): Tensor` - Move to CUDA

### Utilities

- `tensor.toArray(): number[]` - Convert to JavaScript array
- `tensor.toString(): string` - String representation

## License

MIT
