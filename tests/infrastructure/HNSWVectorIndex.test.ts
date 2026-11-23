import { describe, it, expect, beforeEach } from 'vitest';
import { HNSWVectorIndex } from '../../src/infrastructure/hnsw/HNSWVectorIndex';
import { Vector } from '../../src/domain/models/Vector';
import { DistanceMetric } from '../../src/domain/models/DistanceMetric';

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
        vector: Vector.random(16).normalize()
      });
    }

    index.insertBatch(vectors);
    expect(index.size()).toBe(30);

    const avgConn = index.getAverageConnectivity();
    expect(avgConn).toBeGreaterThan(0);
  });
});
