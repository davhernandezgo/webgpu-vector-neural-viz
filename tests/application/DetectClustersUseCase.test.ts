import { describe, it, expect } from 'vitest';
import { DetectClustersUseCase } from '../../src/application/use-cases/DetectClustersUseCase';
import { SyntheticEmbeddingGenerator } from '../../src/infrastructure/synthetic/SyntheticEmbeddingGenerator';

describe('DetectClustersUseCase Application', () => {
  it('should compute cluster statistics, point counts and variances', () => {
    const { points, clusters } = SyntheticEmbeddingGenerator.generateDataset(36, 16);
    const useCase = new DetectClustersUseCase();

    const stats = useCase.execute(points, clusters);

    expect(stats.length).toBe(clusters.length);
    for (const s of stats) {
      expect(s.pointCount).toBeGreaterThan(0);
      expect(s.variance).toBeGreaterThanOrEqual(0);
      expect(s.density).toBeGreaterThan(0);
    }
  });
});
