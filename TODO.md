# TyTorch Refactoring TODO

## Current Status
**Completed: 11/27 operations**
**Total Tests: 284 passing**

## Completed Operations ✅

### Arithmetic Operations (8)
1. ✅ **add** - Element-wise addition (tensor + tensor, tensor + scalar)
2. ✅ **add_** - In-place element-wise addition
3. ✅ **sub** - Element-wise subtraction (tensor - tensor, tensor - scalar)
4. ✅ **sub_** - In-place element-wise subtraction
5. ✅ **mul** - Element-wise multiplication (tensor * tensor, tensor * scalar)
6. ✅ **mul_** - In-place element-wise multiplication
7. ✅ **div** - Element-wise division (tensor / tensor, tensor / scalar)
8. ✅ **div_** - In-place element-wise division

### Matrix Operations (1)
9. ✅ **matmul** - Matrix multiplication (supports vector dot products, matrix-vector, matrix-matrix)

### Reduction Operations (2)
10. ✅ **sum** - Sum all elements of a tensor to a scalar
11. ✅ **mean** - Compute arithmetic mean of all elements

## Remaining Operations (16)

### Device/Dtype Conversion (4)
- [ ] **to** - Generic device/dtype conversion method
- [ ] **cpu** - Move tensor to CPU device
- [ ] **cuda** - Move tensor to CUDA device (if available)
- [ ] **mps** - Move tensor to MPS device (Apple Silicon)

### Dtype Shortcuts (4)
- [ ] **float** - Convert to float32 dtype
- [ ] **double** - Convert to float64 dtype
- [ ] **int** - Convert to int32 dtype
- [ ] **long** - Convert to int64 dtype

### Property Accessors (3)
- [ ] **shape** - Get tensor shape (property/getter)
- [ ] **dtype** - Get tensor dtype (property/getter)
- [ ] **device** - Get tensor device (property/getter)

### Conversion Methods (2)
- [ ] **toArray** - Convert tensor to JavaScript array
- [ ] **toString** - Convert tensor to string representation

### Additional (3)
- [ ] Any other instance methods in tensor.cpp not yet covered

## Extraction Pattern Established

For each operation, we follow this pattern:

1. Create `src/native/ops/{operation}.h` with:
   - Include guards
   - Forward declaration of Tensor class
   - TensorOps namespace with function declaration

2. Create `src/native/ops/{operation}.cpp` with:
   - Implementation in TensorOps namespace
   - Proper error handling
   - Delegation to PyTorch operations

3. Update `src/native/tensor.h`:
   - Add `#include "ops/{operation}.h"` to includes section

4. Update `src/native/tensor.cpp`:
   - Replace method implementation with delegation to `TensorOps::{Operation}`
   - Add comment: `// Implementation moved to ops/{operation}.cpp`

5. Update `binding.gyp`:
   - Add `"src/native/ops/{operation}.cpp"` to sources array

6. Build and test:
   - Run `pnpm build`
   - Run `pnpm test` to ensure existing tests pass

7. Create test files:
   - `test/cpu/{operation}.test.ts` - CPU device tests (10-16 tests)
   - `test/mps/{operation}.test.ts` - MPS device tests (mirror CPU tests)

8. Final verification:
   - Run `pnpm test` to ensure all tests pass

## Test Patterns

### Test Structure
- Use `torch.ones()`, `torch.zeros()`, `torch.tensor()` for creating test data
- Avoid using `torch.tensor()` with 2D arrays directly (not implemented yet)
- For 2D tensors, use `torch.ones([rows, cols])` and `.mul()` to set values
- Use `expectTensorValues()`, `expectDevice()`, `expectShape()` helpers

### Test Categories (per operation)
1. **Basic Operations** - Core functionality
2. **Different Values** - Positive, negative, mixed, zeros, decimals
3. **Scaled Tensors** - Operations on modified tensors
4. **Chaining** - Method chaining support
5. **Edge Cases** - Single elements, large tensors, special cases

### Notes
- MPS tests must include `beforeAll()` hook to skip if MPS unavailable
- MPS results must call `.cpu()` before assertions
- Scalar results should be wrapped in arrays: `expectTensorValues(result, [42])`
- Shape is a property, not a method: use `result.shape` not `result.shape()`

## Next Steps

1. Continue extracting remaining operations in order
2. Consider whether property accessors need different pattern
3. Keep all tests passing after each extraction
