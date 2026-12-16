import { describe, it, expect, beforeEach } from 'vitest';
import { HNSWVectorIndex } from '../../src/infrastructure/hnsw/HNSWVectorIndex';
import { Vector } from '../../src/domain/models/Vector';
import { DistanceMetric, computeDistance } from '../../src/domain/models/DistanceMetric';

function createDeterministicVector(seed: number, dim: number): Vector {
  const values = new Float32Array(dim);
  let state = seed >>> 0;
  for (let i = 0; i < dim; i++) {
    state = (state * 1664525 + 1013904223) >>> 0;
    values[i] = (state / 0xffffffff) * 2 - 1;
  }
  return new Vector(values).normalize();
}

describe('HNSWVectorIndex Infrastructure', () => {
  let index: HNSWVectorIndex;

  beforeEach(() => {
    index = new HNSWVectorIndex({
      m: 8,
      efConstruction: 32,
      efSearch: 16,
      metric: DistanceMetric.COSINE
    });
  });

  it('should initialize empty and report size 0', () => {
    expect(index.size()).toBe(0);
    expect(index.search(Vector.zeros(4), 5)).toEqual([]);
  });

  it('should insert single vector and retrieve it', () => {
    const v1 = new Vector([1, 0, 0, 0]);
    index.insert('v1', v1);

    expect(index.size()).toBe(1);

    const query = new Vector([0.9, 0.1, 0, 0]);
    const results = index.search(query, 1);

    expect(results.length).toBe(1);
    expect(results[0].id).toBe('v1');
    expect(results[0].similarity).toBeGreaterThan(0.95);
  });

  it('should perform nearest neighbor retrieval across multi-vector batch', () => {
    const items = [
      { id: 'north', vector: new Vector([0, 1, 0]) },
      { id: 'east', vector: new Vector([1, 0, 0]) },
      { id: 'south', vector: new Vector([0, -1, 0]) },
      { id: 'west', vector: new Vector([-1, 0, 0]) }
    ];

    index.insertBatch(items);
    expect(index.size()).toBe(4);

    const query = new Vector([0.8, 0.2, 0]); // Near east
    const results = index.search(query, 2);

    expect(results.length).toBe(2);
    expect(results[0].id).toBe('east');
    expect(results[0].similarity).toBeGreaterThan(results[1].similarity);
  });

  it('should maintain graph connectivity and positive average degree', () => {
    const vectors: Array<{ id: string; vector: Vector }> = [];
    for (let i = 0; i < 30; i++) {
      vectors.push({
        id: `node-${i}`,
        vector: createDeterministicVector(i + 1, 16)
      });
    }

    index.insertBatch(vectors);
    expect(index.size()).toBe(30);

    const avgConn = index.getAverageConnectivity();
    expect(avgConn).toBeGreaterThan(0);
  });

  it('achieves high recall@10 with heuristic neighbor selection on multi-cluster embeddings', () => {
    const hnsw = new HNSWVectorIndex({
      m: 12,
      efConstruction: 64,
      efSearch: 48,
      metric: DistanceMetric.COSINE,
      useHeuristicSelection: true
    });

    const dim = 16;
    const dataset: Array<{ id: string; vector: Vector }> = [];
    const anchors = [
      createDeterministicVector(101, dim),
      createDeterministicVector(202, dim),
      createDeterministicVector(303, dim),
      createDeterministicVector(404, dim)
    ];

    for (let i = 0; i < 240; i++) {
      const anchor = anchors[i % anchors.length];
      const jitter = createDeterministicVector(1000 + i, dim);
      const mixed = new Float32Array(dim);
      for (let d = 0; d < dim; d++) {
        mixed[d] = anchor.values[d] * 0.8 + jitter.values[d] * 0.2;
      }
      dataset.push({ id: `pt-${i}`, vector: new Vector(mixed).normalize() });
    }

    hnsw.insertBatch(dataset);

    let totalRecall = 0;
    const queries = 10;
    for (let q = 0; q < queries; q++) {
      const query = createDeterministicVector(5000 + q, dim);
      const exactTop10 = new Set(
        dataset
          .map(d => ({ id: d.id, dist: computeDistance(query, d.vector, DistanceMetric.COSINE) }))
          .sort((a, b) => a.dist - b.dist)
          .slice(0, 10)
          .map(r => r.id)
      );

      const approx = hnsw.search(query, 10, 48);
      const hits = approx.filter(r => exactTop10.has(r.id)).length;
      totalRecall += hits / 10;
    }

    const avgRecall = totalRecall / queries;
    expect(avgRecall).toBeGreaterThanOrEqual(0.9);
  });

  it('guards against vector dimension mismatches, non-positive topK, and m < 2', () => {
    const safeIndex = new HNSWVectorIndex({ m: 1 });
    safeIndex.insert('v1', new Vector([1, 0, 0]));

    expect(safeIndex.search(new Vector([1, 0, 0]), 0)).toEqual([]);
    expect(() => safeIndex.insert('v2', new Vector([1, 0]))).toThrow(/dimension mismatch/i);
    expect(() => safeIndex.search(new Vector([1, 0]), 1)).toThrow(/dimension mismatch/i);

    safeIndex.clear();
    safeIndex.insert('v-new', new Vector([1, 0]));
    expect(safeIndex.size()).toBe(1);
  });
});
