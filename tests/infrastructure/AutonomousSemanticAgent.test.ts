import { describe, it, expect } from 'vitest';
import { AutonomousSemanticAgent } from '../../src/infrastructure/agent/AutonomousSemanticAgent';
import { EmbeddingPoint } from '../../src/domain/models/EmbeddingPoint';
import { Cluster } from '../../src/domain/models/Cluster';
import { Vector } from '../../src/domain/models/Vector';

describe('AutonomousSemanticAgent Infrastructure', () => {
  it('emits finite bounded outlier metrics even when no valid cluster centroids exist', () => {
    const agent = new AutonomousSemanticAgent();
    const outlierPoint = new EmbeddingPoint({
      id: 'outlier-1',
      label: 'Outlier Node',
      vector: new Vector([1, 0, 0, 0]),
      clusterId: 'cluster-outlier',
      metadata: { isOutlier: true }
    });
    const emptyCluster = new Cluster({
      id: 'c1',
      name: 'Empty Cluster',
      color: [1, 1, 1]
    });

    const report = agent.analyzeGraphTopology([outlierPoint], [emptyCluster], 12);
    expect(report.outliers.length).toBe(1);
    expect(Number.isFinite(report.outliers[0].distanceToNearestCentroid)).toBe(true);
    expect(report.outliers[0].distanceToNearestCentroid).toBe(1.0);
    expect(report.outliers[0].anomalyScore).toBe(1.0);
  });
});
