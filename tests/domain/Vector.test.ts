import { describe, it, expect } from 'vitest';
import { Vector } from '../../src/domain/models/Vector';
import { DistanceMetric, computeDistance, computeSimilarity } from '../../src/domain/models/DistanceMetric';

describe('Vector Domain Model', () => {
  it('should initialize correctly with valid dimensions', () => {
    const v = new Vector([1, 2, 3]);
    expect(v.dimension).toBe(3);
    expect(v.values[0]).toBe(1);
    expect(v.values[1]).toBe(2);
    expect(v.values[2]).toBe(3);
  });

  it('should throw an error for empty or invalid dimensions', () => {
    expect(() => new Vector([])).toThrow('Vector dimension must be strictly positive');
    expect(() => Vector.zeros(0)).toThrow('Dimension must be greater than zero');
  });

  it('should compute magnitude and normalized unit vector', () => {
    const v = new Vector([3, 4, 0]);
    expect(v.magnitudeSq()).toBe(25);
    expect(v.magnitude()).toBe(5);

    const unit = v.normalize();
    expect(unit.magnitude()).toBeCloseTo(1.0, 5);
    expect(unit.values[0]).toBeCloseTo(0.6, 5);
    expect(unit.values[1]).toBeCloseTo(0.8, 5);
  });

  it('should compute dot product and cosine similarity correctly', () => {
    const a = new Vector([1, 0, 0]);
    const b = new Vector([0, 1, 0]);
    const c = new Vector([1, 0, 0]);

    expect(a.dot(b)).toBe(0);
    expect(a.dot(c)).toBe(1);

    expect(a.cosineSimilarity(b)).toBe(0);
    expect(a.cosineSimilarity(c)).toBe(1);

    const opposite = new Vector([-1, 0, 0]);
    expect(a.cosineSimilarity(opposite)).toBe(-1);
  });

  it('should compute Euclidean distance correctly', () => {
    const a = new Vector([0, 0, 0]);
    const b = new Vector([0, 3, 4]);

    expect(a.euclideanDistance(b)).toBe(5);
    expect(a.euclideanDistanceSq(b)).toBe(25);
  });

  it('should compute DistanceMetric variants consistently', () => {
    const a = new Vector([1, 0, 0]);
    const b = new Vector([1, 0, 0]);
    const c = new Vector([0, 1, 0]);

    expect(computeDistance(a, b, DistanceMetric.COSINE)).toBeCloseTo(0);
    expect(computeDistance(a, c, DistanceMetric.COSINE)).toBeCloseTo(1);
    expect(computeSimilarity(a, b, DistanceMetric.COSINE)).toBe(1);
  });

  it('should throw error when operations are performed on mismatched dimensions', () => {
    const a = new Vector([1, 2]);
    const b = new Vector([1, 2, 3]);

    expect(() => a.dot(b)).toThrow(/Dimension mismatch/);
    expect(() => a.euclideanDistance(b)).toThrow(/Dimension mismatch/);
    expect(() => a.add(b)).toThrow(/Dimension mismatch/);
  });
});
