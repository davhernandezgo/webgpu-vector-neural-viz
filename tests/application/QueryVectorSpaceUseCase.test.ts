import { describe, it, expect, beforeEach } from 'vitest';
import { QueryVectorSpaceUseCase } from '../../src/application/use-cases/QueryVectorSpaceUseCase';
import { HNSWVectorIndex } from '../../src/infrastructure/hnsw/HNSWVectorIndex';
import { Vector } from '../../src/domain/models/Vector';

describe('QueryVectorSpaceUseCase Application', () => {
  let useCase: QueryVectorSpaceUseCase;
  let index: HNSWVectorIndex;

  beforeEach(() => {
    index = new HNSWVectorIndex();
    useCase = new QueryVectorSpaceUseCase(index);
  });

  it('should query nearest neighbors and return ranked results with latency telemetry', () => {
    const v1 = new Vector([1, 0, 0]);
    const v2 = new Vector([0.9, 0.1, 0]);
    const v3 = new Vector([0, 1, 0]);

    index.insertBatch([
      { id: 'p1', vector: v1 },
      { id: 'p2', vector: v2 },
      { id: 'p3', vector: v3 }
    ]);

    const query = new Vector([0.95, 0.05, 0]);
    const response = useCase.execute({
      queryVector: query,
      topK: 2,
      efSearch: 10
    });

    expect(response.results.length).toBe(2);
    expect(response.latencyUs).toBeGreaterThanOrEqual(0);
    expect(response.results[0].similarity).toBeGreaterThan(0.9);
  });

  it('should filter results by minSimilarity threshold', () => {
    index.insertBatch([
      { id: 'close', vector: new Vector([1, 0, 0]) },
      { id: 'orthogonal', vector: new Vector([0, 1, 0]) }
    ]);

    const query = new Vector([1, 0, 0]);
    const response = useCase.execute({
      queryVector: query,
      topK: 5,
      minSimilarity: 0.8
    });

    expect(response.results.length).toBe(1);
    expect(response.results[0].id).toBe('close');
  });

  it('should support metadata predicate filtering via IVectorIndex.searchFiltered', () => {
    index.insertBatch([
      { id: 'policy-a', vector: new Vector([1, 0, 0]) },
      { id: 'agent-b', vector: new Vector([0.99, 0.01, 0]) },
      { id: 'policy-c', vector: new Vector([0.85, 0.15, 0]) }
    ]);

    const response = useCase.execute({
      queryVector: new Vector([1, 0, 0]),
      topK: 2,
      predicate: id => id.startsWith('policy-')
    });

    expect(response.results.map(r => r.id)).toEqual(['policy-a', 'policy-c']);
  });
});
