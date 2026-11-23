import { EmbeddingPoint } from '../models/EmbeddingPoint';
import { Cluster } from '../models/Cluster';
import { AgentAnalysisReport, AgentQueryIntent } from '../models/AgentTypes';
import { HNSWSearchResult } from '../models/HNSWTypes';

export interface ISemanticAgent {
  analyzeGraphTopology(
    points: EmbeddingPoint[],
    clusters: Cluster[],
    latencyUs: number
  ): AgentAnalysisReport;

  executeAgenticQuery(
    intent: AgentQueryIntent,
    points: EmbeddingPoint[],
    clusters: Cluster[],
    searchResults: HNSWSearchResult[]
  ): {
    interpretedIntent: string;
    focusNodes: string[];
    clusterAttribution: string;
    confidenceScore: number;
    reasoningTrace: string[];
  };
}
