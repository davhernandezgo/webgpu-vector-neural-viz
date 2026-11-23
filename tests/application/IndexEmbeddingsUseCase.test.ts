import { describe, it, expect, beforeEach } from 'vitest';
import { IndexEmbeddingsUseCase } from '../../src/application/use-cases/IndexEmbeddingsUseCase';
import { HNSWVectorIndex } from '../../src/infrastructure/hnsw/HNSWVectorIndex';
import { FallbackComputeEngine } from '../../src/infrastructure/webgpu/FallbackComputeEngine';
import { SyntheticEmbeddingGenerator } from '../../src/infrastructure/synthetic/SyntheticEmbeddingGenerator';

describe('IndexEmbeddingsUseCase Application', () => {
  let useCase: IndexEmbeddingsUseCase;
  let index: HNSWVectorIndex;
  let engine: FallbackComputeEngine;

  beforeEach(async () => {
    index = new HNSWVectorIndex();
    engine = new FallbackComputeEngine();
    await engine.initialize(100);
    useCase = new IndexEmbeddingsUseCase(index, engine);
  });

  it('should index batch of embeddings and compute 3D projections', async () => {
    const { points, clusters } = SyntheticEmbeddingGenerator.generateDataset(24, 16);

    const response = await useCase.execute({ points, clusters });

    expect(response.indexedCount).toBe(points.length);
    expect(response.positions3D.length).toBe(points.length * 3);
    expect(index.size()).toBe(points.length);

    // Verify 3D positions assigned to points
    expect(points[0].projectedPosition.length).toBe(3);
    // Verify cluster centroids updated
    const activeCluster = clusters.find(c => c.id === points[0].clusterId);
    expect(activeCluster?.centroid).not.toBeNull();
  });

  it('should handle empty input gracefully', async () => {
    const response = await useCase.execute({ points: [], clusters: [] });
    expect(response.indexedCount).toBe(0);
    expect(response.positions3D.length).toBe(0);
  });
});
