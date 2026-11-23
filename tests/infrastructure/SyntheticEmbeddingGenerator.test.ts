import { describe, it, expect } from 'vitest';
import { SyntheticEmbeddingGenerator } from '../../src/infrastructure/synthetic/SyntheticEmbeddingGenerator';

describe('SyntheticEmbeddingGenerator Infrastructure', () => {
  it('should generate balanced dataset across defined concept clusters', () => {
    const { points, clusters } = SyntheticEmbeddingGenerator.generateDataset(60, 32, 0.1);

    expect(clusters.length).toBe(6);
    expect(points.length).toBe(66); // 60 + 6 outliers (10%)

    const firstPoint = points[0];
    expect(firstPoint.vector.dimension).toBe(32);
    expect(firstPoint.vector.magnitude()).toBeCloseTo(1.0, 4);
    expect(firstPoint.clusterId).toBeDefined();
    expect(firstPoint.clusterColor.length).toBe(3);
  });

  it('should generate cluster-specific domain tags and metadata', () => {
    const { points } = SyntheticEmbeddingGenerator.generateDataset(30, 16);
    const reasonedPoint = points.find(p => p.clusterId === 'cluster-reasoning');

    expect(reasonedPoint).toBeDefined();
    expect(reasonedPoint!.metadata.semanticDomain).toBeDefined();
  });
});
