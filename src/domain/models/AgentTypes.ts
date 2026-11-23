import { Vector } from './Vector';

export interface AgentQueryIntent {
  queryText: string;
  queryVector?: Vector;
  targetCluster?: string;
  similarityThreshold?: number;
  topK?: number;
  detectDrift?: boolean;
}

export interface SemanticClusterShift {
  clusterId: string;
  clusterName: string;
  driftMagnitude: number;
  trend: 'converging' | 'diverging' | 'stable';
  details: string;
}

export interface SemanticOutlier {
  nodeId: string;
  label: string;
  distanceToNearestCentroid: number;
  anomalyScore: number;
  suggestedAction: string;
}

export interface AgentAnalysisReport {
  timestamp: number;
  totalEmbeddingsAnalyzed: number;
  activeClustersCount: number;
  clusterShifts: SemanticClusterShift[];
  outliers: SemanticOutlier[];
  graphHealth: {
    averageConnectivity: number;
    isolatedNodesCount: number;
    hnswSearchLatencyUs: number;
  };
  executiveSummary: string;
  recommendations: string[];
}
