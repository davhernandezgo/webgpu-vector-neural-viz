import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';
import { ISemanticAgent } from '../../domain/ports/ISemanticAgent';
import { AgentAnalysisReport } from '../../domain/models/AgentTypes';

export class AgenticSemanticDriftUseCase {
  constructor(private readonly semanticAgent: ISemanticAgent) {}

  execute(
    points: EmbeddingPoint[],
    clusters: Cluster[],
    searchLatencyUs: number
  ): AgentAnalysisReport {
    return this.semanticAgent.analyzeGraphTopology(points, clusters, searchLatencyUs);
  }
}
