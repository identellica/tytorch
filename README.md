# TyTorch

TypeScript bindings for PyTorch via libtorch. Brings the full power of PyTorch
to Node.js with complete type safety.

## Features

- 🔥 Full TypeScript support with complete type definitions
- ⚡ Direct bindings to libtorch (PyTorch C++ API)
- 🎯 Familiar PyTorch-style API
- 🖥️ Support for CPU, CUDA, and Apple Silicon (MPS) devices
- 🚀 Zero-copy operations where possible
- 🧪 Comprehensive test coverage (324 tests)
- 📦 ES Module support

## Installation

```bash
npm install tytorch
# or
pnpm install tytorch
```

This will automatically build the native addon using node-gyp.

### Requirements

- Node.js >= 24.0.0
- PyTorch (libtorch) installed on your system
- C++17 compatible compiler

## Quick Start

```typescript
import { torch } from 'tytorch';

// Create tensors
const a = torch.ones([2, 3]);
const b = torch.zeros([2, 3]);
const c = torch.randn([2, 3]);

// Basic operations
const sum = a.add(b);
const product = a.mul(c);
const matmul = a.matmul(b.transpose());

// Functional API
const result = torch.add(a, b);

// Properties
console.log(a.shape);   // [2, 3]
console.log(a.dtype);   // 'float32'
console.log(a.device);  // 'cpu'

// Device management
if (torch.cuda.is_available()) {
  const gpu_tensor = a.cuda();
}

// Apple Silicon MPS support
if (torch.mps.is_available()) {
  const mps_tensor = a.mps();
}
```

## Documentation

- **[TODO.md](./TODO.md)** - Development roadmap and feature status
- **[CLAUDE.md](./CLAUDE.md)** - Detailed project architecture and development
  guide

## Current Status

**Phase 1: Core Refactoring** ✅ **COMPLETE**

- All 24 tensor operations extracted to modular files
- Test suite reorganized (unit/cpu/mps)
- 324 tests passing
- Clean, maintainable architecture

**Phase 2: Essential ML Methods** 🚧 **IN PROGRESS**

- Implementing methods needed for real machine learning
- See [TODO.md](./TODO.md) for detailed roadmap

## API Reference

### Tensor Creation

```typescript
torch.zeros(shape: number[], options?: TensorOptions): Tensor
torch.ones(shape: number[], options?: TensorOptions): Tensor
torch.randn(shape: number[], options?: TensorOptions): Tensor
torch.tensor(data: number[], options?: TensorOptions): Tensor
```

**Options:**

```typescript
interface TensorOptions {
  dtype?: 'float32' | 'float64' | 'int32' | 'int64';
  device?: 'cpu' | 'cuda' | 'mps';
}
```

### Arithmetic Operations

```typescript
// Element-wise operations
tensor.add(other: Tensor | number): Tensor
tensor.sub(other: Tensor | number): Tensor
tensor.mul(other: Tensor | number): Tensor
tensor.div(other: Tensor | number): Tensor

// In-place variants (modify tensor in place)
tensor.add_(other: Tensor | number): Tensor
tensor.sub_(other: Tensor | number): Tensor
tensor.mul_(other: Tensor | number): Tensor
tensor.div_(other: Tensor | number): Tensor
```

### Matrix Operations

```typescript
tensor.matmul(other: Tensor): Tensor  // Matrix multiplication
```

### Reductions

```typescript
tensor.sum(): Tensor   // Sum all elements to scalar
tensor.mean(): Tensor  // Mean of all elements
```

### Device Management

```typescript
tensor.cpu(): Tensor    // Move to CPU
tensor.cuda(): Tensor   // Move to CUDA (if available)
tensor.mps(): Tensor    // Move to MPS (Apple Silicon)
tensor.to(device: string, dtype?: string): Tensor  // Generic conversion
```

### Dtype Conversions

```typescript
tensor.float(): Tensor   // Convert to float32
tensor.double(): Tensor  // Convert to float64
tensor.int(): Tensor     // Convert to int32
tensor.long(): Tensor    // Convert to int64
```

### Properties

```typescript
tensor.shape: number[]   // Tensor shape
tensor.dtype: string     // Data type ('float32', 'float64', 'int32', etc.)
tensor.device: string    // Device ('cpu', 'cuda', 'mps')
```

### Utilities

```typescript
tensor.toArray(): number[]    // Convert to JavaScript array
tensor.toString(): string     // String representation (PyTorch format)
```

### Functional API

Most operations are available in functional form:

```typescript
torch.add(a: Tensor, b: Tensor | number): Tensor
torch.sub(a: Tensor, b: Tensor | number): Tensor
torch.mul(a: Tensor, b: Tensor | number): Tensor
torch.div(a: Tensor, b: Tensor | number): Tensor
torch.matmul(a: Tensor, b: Tensor): Tensor
```

## Development

### Build Commands

```bash
# Build native addon
pnpm build:native

# Build TypeScript
pnpm build:ts

# Build everything
pnpm build
```

### Testing

```bash
# Run all tests
pnpm test

# Run unit tests only (no device requirements)
pnpm test:unit

# Run CPU tests only
pnpm test:cpu

# Run MPS tests only (requires Apple Silicon)
pnpm test:mps

# Watch mode
pnpm test:watch

# UI mode
pnpm test:ui
```

### Test Organization

- **Unit Tests** (`test/unit/`) - Device-agnostic core functionality
- **CPU Tests** (`test/cpu/`) - CPU-specific tests (128 tests)
- **MPS Tests** (`test/mps/`) - Apple Silicon GPU tests (159 tests)

## Project Structure

```
tytorch/
├── src/
│   ├── index.ts              # TypeScript entry point
│   └── native/
│       ├── addon.cpp         # N-API initialization
│       ├── tensor.h/cpp      # Tensor class
│       ├── utils.h/cpp       # Utilities
│       └── ops/              # Modular operations (one file per op)
│           ├── add.h/cpp
│           ├── mul.h/cpp
│           ├── matmul.h/cpp
│           └── ...
├── test/
│   ├── unit/                 # Unit tests
│   ├── cpu/                  # CPU tests
│   └── mps/                  # MPS tests
├── binding.gyp               # Node-gyp configuration
└── package.json
```

## Roadmap

See [TODO.md](./TODO.md) for the complete development roadmap.

**Coming Soon:**

- Tensor shape operations (reshape, transpose, squeeze, unsqueeze)
- Autograd support (backward, gradients)
- Activation functions (relu, sigmoid, softmax)
- Loss functions (cross_entropy, mse_loss)
- Indexing and slicing
- More tensor operations

## Performance

TyTorch uses libtorch (PyTorch's C++ API) directly, providing:

- Zero-copy operations where possible
- Full access to PyTorch's optimized kernels
- Native CUDA and MPS acceleration
- Minimal JavaScript/C++ boundary overhead

## Contributing

See [CLAUDE.md](./CLAUDE.md) for detailed development guidelines and
architecture documentation.

## Platform Support

- **macOS** (tested on Apple Silicon with MPS)
- **Linux** (with CUDA support)
- **Windows** (experimental)

## License

Apache 2.0

Copyright (C) 2025 Identellica LLC

## Acknowledgments

Built on top of [PyTorch](https://pytorch.org/) via libtorch.
