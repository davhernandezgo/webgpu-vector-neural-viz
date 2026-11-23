import { describe, it, expect } from 'vitest';
import { AgenticSemanticDriftUseCase } from '../../src/application/use-cases/AgenticSemanticDriftUseCase';
import { AutonomousSemanticAgent } from '../../src/infrastructure/agent/AutonomousSemanticAgent';
import { SyntheticEmbeddingGenerator } from '../../src/infrastructure/synthetic/SyntheticEmbeddingGenerator';

describe('AgenticSemanticDriftUseCase Application', () => {
  it('should generate topological health report and detect outliers', () => {
    const { points, clusters } = SyntheticEmbeddingGenerator.generateDataset(50, 16, 0.1);
    const agent = new AutonomousSemanticAgent();
    const useCase = new AgenticSemanticDriftUseCase(agent);

    // Initial establishment
    for (const c of clusters) {
      c.updateCentroid(points.filter(p => p.clusterId === c.id).map(p => p.vector));
    }

    const report = useCase.execute(points, clusters, 120);

    expect(report.totalEmbeddingsAnalyzed).toBe(points.length);
    expect(report.activeClustersCount).toBe(clusters.length);
    expect(report.graphHealth.hnswSearchLatencyUs).toBe(120);
    expect(report.executiveSummary).toContain('Autonomous topology check complete');
    expect(report.recommendations.length).toBeGreaterThan(0);
    expect(report.outliers.length).toBeGreaterThan(0);
  });
});
