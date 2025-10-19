# TyTorch Project Overview

## What is TyTorch?

TyTorch is a TypeScript/Node.js binding for PyTorch, providing access to
PyTorch's tensor operations via libtorch. It's a native Node.js addon that
bridges JavaScript/TypeScript with PyTorch's C++ API.

## Project Goal

We are **refactoring the codebase** to extract tensor operations from a
monolithic `tensor.cpp` file into separate, modular operation files. This
improves code organization, maintainability, and follows a cleaner architectural
pattern.

**Current Progress:** [See TODO.md](./TODO.md) for detailed task list and
status.

## Project Structure

```
tytorch/
├── src/
│   ├── index.ts                      # TypeScript entry point
│   └── native/
│       ├── addon.cpp                 # N-API addon initialization
│       ├── tensor.h                  # Tensor class header
│       ├── tensor.cpp                # Tensor class implementation (being refactored)
│       ├── utils.h/cpp               # Utility functions
│       └── ops/                      # Operation files (ONE per operation)
│           ├── add.h/cpp             # Element-wise addition
│           ├── add_.h/cpp            # In-place addition
│           ├── sub.h/cpp             # Element-wise subtraction
│           ├── sub_.h/cpp            # In-place subtraction
│           ├── mul.h/cpp             # Element-wise multiplication
│           ├── mul_.h/cpp            # In-place multiplication
│           ├── div.h/cpp             # Element-wise division
│           ├── div_.h/cpp            # In-place division
│           ├── matmul.h/cpp          # Matrix multiplication
│           ├── sum.h/cpp             # Sum reduction
│           └── mean.h/cpp            # Mean reduction
├── test/
│   ├── unit/                          # Unit/functional tests
│   ├── cpu/                           # CPU device-specific tests
│   ├── mps/                           # MPS device-specific tests
│   └── helpers/
│       └── assertions.ts              # Test helper functions
├── binding.gyp                       # Node-gyp build configuration
├── package.json                      # Project configuration (type: "module")
└── tsconfig.json                     # TypeScript configuration
```

## Technology Stack

- **Language:** C++ (native code), TypeScript (bindings)
- **Build System:** node-gyp
- **Package Manager:** pnpm (v10.17.0)
- **Testing Framework:** Vitest
- **Node API:** N-API (node-addon-api)
- **PyTorch:** libtorch (located at
  `/opt/homebrew/lib/python3.11/site-packages/torch`)
- **Platform:** macOS (Darwin 25.0.0) with Apple Silicon (MPS support)
- **Module System:** ES Modules (`"type": "module"` in package.json)

## Architectural Conventions

### File Organization Pattern

**ONE C++ file per operation:**

- Header file: `src/native/ops/{operation}.h`
- Implementation file: `src/native/ops/{operation}.cpp`

**THREE test files per operation (one per test suite):**

- Unit tests: `test/unit/{operation}.test.ts`
- CPU tests: `test/cpu/{operation}.test.ts`
- MPS tests: `test/mps/{operation}.test.ts`

### Code Structure Pattern

#### 1. Operation Header File (`ops/{operation}.h`)

```cpp
#ifndef TENSOR_OPS_{OPERATION}_H
#define TENSOR_OPS_{OPERATION}_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value {Operation}(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
```

#### 2. Operation Implementation File (`ops/{operation}.cpp`)

```cpp
#include "{operation}.h"
#include "../tensor.h"
#include "../utils.h"
#include <torch/torch.h>

namespace TensorOps {

Napi::Value {Operation}(Tensor* self, const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  // Error handling and argument validation

  // PyTorch operation
  torch::Tensor result = self->tensor.{operation}(...);

  return Tensor::NewInstance(env, result);
}

}  // namespace TensorOps
```

#### 3. Tensor Class Method (tensor.cpp)

```cpp
Napi::Value Tensor::{Operation}(const Napi::CallbackInfo& info) {
  // Implementation moved to ops/{operation}.cpp
  return TensorOps::{Operation}(this, info);
}
```

#### 4. Include in Header (tensor.h)

```cpp
#include "ops/{operation}.h"
```

#### 5. Add to Build (binding.gyp)

```json
"sources": [
  ...
  "src/native/ops/{operation}.cpp"
]
```

### Testing Conventions

#### Test File Structure

```typescript
import { describe, it, expect } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('CPU: {operation}', () => {
  describe('Category 1', () => {
    it('should do something', () => {
      const a = torch.tensor([1, 2, 3], { device: 'cpu' });
      const result = a.{operation}();

      expectDevice(result, 'cpu');
      expectTensorValues(result, [expected]);
    });
  });
});
```

#### MPS Test Structure

```typescript
import { describe, it, expect, beforeAll } from 'vitest';
import { torch } from '../../src/index.js';
import { expectTensorValues, expectDevice } from '../helpers/assertions.js';

describe('MPS: {operation}', () => {
  // Skip all tests if MPS is not available
  beforeAll(() => {
    try {
      torch.ones([2, 2]).mps();
    } catch (e) {
      throw new Error('MPS is not available - skipping MPS {operation} tests');
    }
  });

  describe('Category 1', () => {
    it('should do something on MPS', () => {
      const a = torch.tensor([1, 2, 3], { device: 'mps' });
      const result = a.{operation}();

      expectDevice(result, 'mps');
      expectTensorValues(result.cpu(), [expected]); // Note: .cpu() for MPS
    });
  });
});
```

#### Test Categories (typically 10-16 tests per operation)

1. **Basic Operations** - Core functionality
2. **Different Values** - Positive, negative, mixed, zeros, decimals
3. **Scaled Tensors** - Operations on modified tensors
4. **Functional API** - torch.{operation}() functions
5. **Chaining** - Method chaining support
6. **Edge Cases** - Single elements, large tensors, special cases

### Important Testing Notes

1. **Tensor Creation:**
   - Use `torch.ones([shape])` for multi-dimensional tensors
   - Use `torch.zeros([shape])` for zero tensors
   - Use `torch.tensor([1D array])` for 1D tensors only
   - **DO NOT** use `torch.tensor([[2D array]])` - not implemented yet
   - For 2D tensors with specific values, use `.mul()` or `.add()` to modify
     ones/zeros

2. **Scalar Results:**
   - Wrap in array for assertions: `expectTensorValues(result, [42])`
   - Not: `expectTensorValues(result, 42)`

3. **Shape Property:**
   - Use `result.shape` (property access)
   - Not: `result.shape()` (not a method)

4. **MPS Device:**
   - Always call `.cpu()` before assertions:
     `expectTensorValues(result.cpu(), [expected])`
   - Include `beforeAll()` hook to skip tests if MPS unavailable

## Build and Test Commands

```bash
# Install dependencies
pnpm install

# Build native code and TypeScript
pnpm build

# Run all test suites (unit + cpu + mps sequentially)
pnpm test

# Run individual test suites
pnpm test:unit   # Unit tests only
pnpm test:cpu    # CPU device tests only
pnpm test:mps    # MPS device tests only

# Run specific test file
pnpm test:unit test/unit/add.test.ts
pnpm test:cpu test/cpu/add.test.ts

# Clean build
rm -rf build dist && pnpm build
```

## Key Implementation Details

### Memory Management

- Automatic via Node.js GC → N-API destructors → PyTorch reference counting
- No manual memory management needed

### In-Place Operations

- Methods ending in `_` modify tensors in place
- Must return `info.This()` to support method chaining
- Example: `add_()`, `sub_()`, `mul_()`, `div_()`

### Broadcasting

- PyTorch automatically handles tensor shape broadcasting
- No special handling needed in bindings

### Device Support

- **CPU:** Always available
- **MPS:** Apple Silicon GPU (available on this system)
- **CUDA:** Not tested/available on this system

## Test Suite Organization

The project uses **three separate test suites** that run sequentially:

1. **Unit Tests** (`pnpm test:unit`) - General functional tests in `test/unit/`
2. **CPU Tests** (`pnpm test:cpu`) - CPU device-specific tests in `test/cpu/`
3. **MPS Tests** (`pnpm test:mps`) - MPS device-specific tests in `test/mps/`

**Running Tests:**
- `pnpm test` runs all three suites sequentially
- Each suite produces its own test report
- When viewing output with `tail`, you'll only see the final suite's summary

**Current Status:**
See [TODO.md](./TODO.md) for the complete list of implemented methods and current progress

## Refactoring Workflow

1. Read current implementation in `tensor.cpp`
2. Create header file in `ops/{operation}.h`
3. Create implementation file in `ops/{operation}.cpp`
4. Update `tensor.h` to include new header
5. Update `tensor.cpp` to delegate to TensorOps
6. Update `binding.gyp` to compile new .cpp file
7. Build: `pnpm build`
8. Verify existing tests pass: `pnpm test`
9. Create `test/unit/{operation}.test.ts`
10. Create `test/cpu/{operation}.test.ts`
11. Create `test/mps/{operation}.test.ts`
12. Run all tests: `pnpm test`
13. Verify all tests pass

## Common Issues and Solutions

### Issue: shape() is not a function

**Solution:** Use `result.shape` (property) not `result.shape()` (method)

### Issue: Expected array length mismatch for scalar

**Solution:** Wrap scalar in array: `expectTensorValues(result, [42])`

### Issue: torch.tensor() with 2D arrays creates empty tensors

**Solution:** Use `torch.ones([rows, cols]).mul(value)` instead

### Issue: MPS tests fail on systems without MPS

**Solution:** Use `beforeAll()` hook to check MPS availability and skip tests

### Issue: Build warnings about unused variables

**Solution:** These are safe to ignore during refactoring (will be cleaned up
later)

## Git Repository

- **Branch:** main
- **Status:** Clean working directory
- **Remote:** Not specified

## Next Session Tasks

See [TODO.md](./TODO.md) for the complete list of remaining operations to
extract.

Suggested next operations:

1. Device conversion methods (cpu, mps, cuda, to)
2. Dtype shortcuts (float, double, int, long)
3. Property accessors (shape, dtype, device)
4. Conversion methods (toArray, toString)
