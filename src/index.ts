import * as path from 'path';

// Load the native addon
const native = require(path.join(__dirname, '../build/Release/tytorch_native.node'));

/**
 * Tensor class - wraps the native tensor with TypeScript
 */
export class Tensor {
  private _native: any;

  constructor(data?: number[] | any) {
    if (data && Array.isArray(data)) {
      this._native = new native.Tensor(data);
    } else if (data && data._native) {
      // Copy constructor from another Tensor
      this._native = data._native;
    } else {
      this._native = data || new native.Tensor();
    }
  }

  /**
   * Add two tensors
   */
  add(other: Tensor): Tensor {
    const result = this._native.add(other._native);
    return new Tensor(result);
  }

  /**
   * Subtract two tensors
   */
  sub(other: Tensor): Tensor {
    const result = this._native.sub(other._native);
    return new Tensor(result);
  }

  /**
   * Multiply two tensors element-wise
   */
  mul(other: Tensor): Tensor {
    const result = this._native.mul(other._native);
    return new Tensor(result);
  }

  /**
   * Divide two tensors element-wise
   */
  div(other: Tensor): Tensor {
    const result = this._native.div(other._native);
    return new Tensor(result);
  }

  /**
   * Matrix multiplication
   */
  matmul(other: Tensor): Tensor {
    const result = this._native.matmul(other._native);
    return new Tensor(result);
  }

  /**
   * Sum all elements in the tensor
   */
  sum(): Tensor {
    const result = this._native.sum();
    return new Tensor(result);
  }

  /**
   * Mean of all elements in the tensor
   */
  mean(): Tensor {
    const result = this._native.mean();
    return new Tensor(result);
  }

  /**
   * Get the shape of the tensor
   */
  get shape(): number[] {
    return this._native.shape();
  }

  /**
   * Get the data type of the tensor
   */
  get dtype(): string {
    return this._native.dtype();
  }

  /**
   * Get the device the tensor is on
   */
  get device(): string {
    return this._native.device();
  }

  /**
   * Move tensor to CPU
   */
  cpu(): Tensor {
    const result = this._native.cpu();
    return new Tensor(result);
  }

  /**
   * Move tensor to CUDA
   */
  cuda(): Tensor {
    const result = this._native.cuda();
    return new Tensor(result);
  }

  /**
   * Convert tensor to JavaScript array
   */
  toArray(): number[] {
    return this._native.toArray();
  }

  /**
   * String representation of the tensor
   */
  toString(): string {
    return this._native.toString();
  }

  // Expose native for internal use
  get _nativeHandle(): any {
    return this._native;
  }
}

/**
 * TyTorch namespace - main API
 */
export namespace torch {
  /**
   * Create a tensor of zeros
   */
  export function zeros(shape: number[]): Tensor {
    const result = native.zeros(shape);
    return new Tensor(result);
  }

  /**
   * Create a tensor of ones
   */
  export function ones(shape: number[]): Tensor {
    const result = native.ones(shape);
    return new Tensor(result);
  }

  /**
   * Create a tensor with random values from normal distribution
   */
  export function randn(shape: number[]): Tensor {
    const result = native.randn(shape);
    return new Tensor(result);
  }

  /**
   * Add two tensors (functional form)
   */
  export function add(a: Tensor, b: Tensor): Tensor {
    const result = native.add(a._nativeHandle, b._nativeHandle);
    return new Tensor(result);
  }

  /**
   * Create tensor from array
   */
  export function tensor(data: number[]): Tensor {
    return new Tensor(data);
  }
}

// Default export
export default torch;
