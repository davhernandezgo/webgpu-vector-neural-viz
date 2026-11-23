import { describe, it, expect } from 'vitest';
import { Cluster } from '../../src/domain/models/Cluster';
import { Vector } from '../../src/domain/models/Vector';

describe('Cluster Domain Model', () => {
  it('should initialize with correct default properties', () => {
    const cluster = new Cluster({
      id: 'c1',
      name: 'Reasoning Cluster',
      color: [1, 0, 0],
      tags: ['cot', 'mcts']
    });

    expect(cluster.id).toBe('c1');
    expect(cluster.name).toBe('Reasoning Cluster');
    expect(cluster.centroid).toBeNull();
    expect(cluster.tags).toContain('cot');
  });

  it('should compute centroid and variance from point collection', () => {
    const cluster = new Cluster({
      id: 'c1',
      name: 'Test Cluster',
      color: [0, 1, 0]
    });

    const p1 = new Vector([10, 0, 0]);
    const p2 = new Vector([0, 10, 0]);
    const p3 = new Vector([0, 0, 10]);

    cluster.updateCentroid([p1, p2, p3]);

    expect(cluster.centroid).not.toBeNull();
    expect(cluster.centroid!.values[0]).toBeCloseTo(3.333, 2);
    expect(cluster.centroid!.values[1]).toBeCloseTo(3.333, 2);
    expect(cluster.centroid!.values[2]).toBeCloseTo(3.333, 2);
    expect(cluster.pointCount).toBe(3);
    expect(cluster.variance).toBeGreaterThan(0);
  });
});
