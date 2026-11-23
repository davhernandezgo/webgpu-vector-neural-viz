import { Vector } from '../models/Vector';

export class VectorInvariants {
  static assertValidDimension(dim: number): void {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`Invalid vector dimension: ${dim}. Dimension must be a positive integer.`);
    }
  }

  static assertMatchingDimensions(a: Vector, b: Vector): void {
    if (a.dimension !== b.dimension) {
      throw new Error(`Vector dimension mismatch: vector A (${a.dimension}) vs vector B (${b.dimension}).`);
    }
  }

  static assertFiniteNumbers(vector: Vector): void {
    const vals = vector.values;
    for (let i = 0; i < vals.length; i++) {
      if (!Number.isFinite(vals[i])) {
        throw new Error(`Vector contains non-finite value at index ${i}: ${vals[i]}`);
      }
    }
  }

  static assertValidSearchParameters(topK: number, efSearch: number): void {
    if (!Number.isInteger(topK) || topK <= 0) {
      throw new Error(`Search topK must be a positive integer, got: ${topK}`);
    }
    if (!Number.isInteger(efSearch) || efSearch < topK) {
      throw new Error(`Search efSearch (${efSearch}) must be >= topK (${topK})`);
    }
  }
}
