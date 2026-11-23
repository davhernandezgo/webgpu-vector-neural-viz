/**
 * Core mathematical Vector representation in high-dimensional space.
 * Engineered for zero-allocation high-frequency operations.
 */
export class Vector {
  readonly values: Float32Array;
  readonly dimension: number;

  constructor(values: ArrayLike<number>) {
    if (!values || values.length === 0) {
      throw new Error('Vector dimension must be strictly positive');
    }
    this.values = values instanceof Float32Array ? values : new Float32Array(values);
    this.dimension = this.values.length;
  }

  static fromArray(arr: number[]): Vector {
    return new Vector(arr);
  }

  static zeros(dimension: number): Vector {
    if (dimension <= 0) throw new Error('Dimension must be greater than zero');
    return new Vector(new Float32Array(dimension));
  }

  static random(dimension: number, scale: number = 1.0): Vector {
    const vals = new Float32Array(dimension);
    for (let i = 0; i < dimension; i++) {
      vals[i] = (Math.random() * 2 - 1) * scale;
    }
    return new Vector(vals);
  }

  magnitudeSq(): number {
    let sum = 0;
    const len = this.values.length;
    for (let i = 0; i < len; i++) {
      const v = this.values[i];
      sum += v * v;
    }
    return sum;
  }

  magnitude(): number {
    return Math.sqrt(this.magnitudeSq());
  }

  normalize(): Vector {
    const mag = this.magnitude();
    if (mag === 0 || isNaN(mag)) {
      throw new Error('Cannot normalize zero or undefined vector');
    }
    const inv = 1 / mag;
    const out = new Float32Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      out[i] = this.values[i] * inv;
    }
    return new Vector(out);
  }

  dot(other: Vector): number {
    if (this.dimension !== other.dimension) {
      throw new Error(`Dimension mismatch: ${this.dimension} vs ${other.dimension}`);
    }
    let sum = 0;
    const a = this.values;
    const b = other.values;
    const len = this.dimension;
    for (let i = 0; i < len; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  }

  cosineSimilarity(other: Vector): number {
    const dotProduct = this.dot(other);
    const magProduct = this.magnitude() * other.magnitude();
    if (magProduct === 0) return 0;
    const val = dotProduct / magProduct;
    // Clamp to valid range [-1, 1] to avoid floating-point overflow
    return Math.max(-1, Math.min(1, val));
  }

  euclideanDistanceSq(other: Vector): number {
    if (this.dimension !== other.dimension) {
      throw new Error(`Dimension mismatch: ${this.dimension} vs ${other.dimension}`);
    }
    let sum = 0;
    const a = this.values;
    const b = other.values;
    const len = this.dimension;
    for (let i = 0; i < len; i++) {
      const diff = a[i] - b[i];
      sum += diff * diff;
    }
    return sum;
  }

  euclideanDistance(other: Vector): number {
    return Math.sqrt(this.euclideanDistanceSq(other));
  }

  add(other: Vector): Vector {
    if (this.dimension !== other.dimension) {
      throw new Error(`Dimension mismatch: ${this.dimension} vs ${other.dimension}`);
    }
    const out = new Float32Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      out[i] = this.values[i] + other.values[i];
    }
    return new Vector(out);
  }

  subtract(other: Vector): Vector {
    if (this.dimension !== other.dimension) {
      throw new Error(`Dimension mismatch: ${this.dimension} vs ${other.dimension}`);
    }
    const out = new Float32Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      out[i] = this.values[i] - other.values[i];
    }
    return new Vector(out);
  }

  scale(factor: number): Vector {
    const out = new Float32Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      out[i] = this.values[i] * factor;
    }
    return new Vector(out);
  }

  toArray(): number[] {
    return Array.from(this.values);
  }
}
