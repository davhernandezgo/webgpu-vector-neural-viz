import { describe, it, expect } from 'vitest';
import { VectorInvariants } from '../../src/domain/invariants/VectorInvariants';
import { Vector } from '../../src/domain/models/Vector';

describe('VectorInvariants', () => {
  it('should validate positive integer dimensions', () => {
    expect(() => VectorInvariants.assertValidDimension(64)).not.toThrow();
    expect(() => VectorInvariants.assertValidDimension(0)).toThrow();
    expect(() => VectorInvariants.assertValidDimension(-5)).toThrow();
    expect(() => VectorInvariants.assertValidDimension(12.5)).toThrow();
  });

  it('should assert dimension matching between vectors', () => {
    const a = Vector.zeros(32);
    const b = Vector.zeros(32);
    const c = Vector.zeros(64);

    expect(() => VectorInvariants.assertMatchingDimensions(a, b)).not.toThrow();
    expect(() => VectorInvariants.assertMatchingDimensions(a, c)).toThrow();
  });

  it('should detect non-finite NaN and Infinity components', () => {
    const valid = new Vector([1.0, 2.0, 3.5]);
    expect(() => VectorInvariants.assertFiniteNumbers(valid)).not.toThrow();

    const withNaN = new Vector([1.0, NaN, 3.5]);
    expect(() => VectorInvariants.assertFiniteNumbers(withNaN)).toThrow(/non-finite/);

    const withInf = new Vector([Infinity, 2.0, 3.5]);
    expect(() => VectorInvariants.assertFiniteNumbers(withInf)).toThrow(/non-finite/);
  });

  it('should validate search parameters (topK and efSearch)', () => {
    expect(() => VectorInvariants.assertValidSearchParameters(10, 32)).not.toThrow();
    expect(() => VectorInvariants.assertValidSearchParameters(0, 32)).toThrow();
    expect(() => VectorInvariants.assertValidSearchParameters(20, 10)).toThrow();
  });
});
