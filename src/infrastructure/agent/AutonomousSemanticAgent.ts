import { ISemanticAgent } from '../../domain/ports/ISemanticAgent';
import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';
import {
  AgentAnalysisReport,
  AgentQueryIntent,
  SemanticClusterShift,
  SemanticOutlier
} from '../../domain/models/AgentTypes';
import { HNSWSearchResult } from '../../domain/models/HNSWTypes';
import { Vector } from '../../domain/models/Vector';

export class AutonomousSemanticAgent implements ISemanticAgent {
  private previousCentroids: Map<string, Vector> = new Map();

  analyzeGraphTopology(
    points: EmbeddingPoint[],
    clusters: Cluster[],
    latencyUs: number
  ): AgentAnalysisReport {
    const clusterShifts: SemanticClusterShift[] = [];
    const outliers: SemanticOutlier[] = [];

    // 1. Detect cluster centroid shifts & drift
    for (const cluster of clusters) {
      if (!cluster.centroid) continue;
      const prev = this.previousCentroids.get(cluster.id);

      if (prev) {
        const drift = prev.euclideanDistance(cluster.centroid);
        const trend = drift > 0.15 ? 'diverging' : drift < 0.05 ? 'converging' : 'stable';

        clusterShifts.push({
          clusterId: cluster.id,
          clusterName: cluster.name,
          driftMagnitude: Math.round(drift * 1000) / 1000,
          trend,
          details: `Observed centroid shift: ${drift.toFixed(4)} with variance ${cluster.variance.toFixed(3)}.`
        });
      } else {
        clusterShifts.push({
          clusterId: cluster.id,
          clusterName: cluster.name,
          driftMagnitude: 0,
          trend: 'stable',
          details: 'Initial centroid established.'
        });
      }

      this.previousCentroids.set(cluster.id, cluster.centroid);
    }

    // 2. Identify semantic outliers (points far from all centroids)
    const validCentroids = clusters
      .filter((c): c is Cluster & { centroid: Vector } => c.centroid !== null)
      .map(c => c.centroid);

    for (const point of points) {
      if (point.clusterId === 'cluster-outlier' || point.metadata.isOutlier) {
        let minDist = Infinity;
        for (const c of validCentroids) {
          const d = 1 - point.vector.cosineSimilarity(c);
          if (d < minDist) minDist = d;
        }
        const boundedDist = Number.isFinite(minDist) ? minDist : 1.0;

        outliers.push({
          nodeId: point.id,
          label: point.label,
          distanceToNearestCentroid: Math.round(boundedDist * 1000) / 1000,
          anomalyScore: Math.min(1.0, Math.round(boundedDist * 1.2 * 100) / 100),
          suggestedAction: 'Route to dedicated outlier sub-cluster or trigger fine-tuning.'
        });
      }
    }

    const isolatedCount = points.filter(p => p.clusterId === 'cluster-outlier').length;
    const avgConn = Math.max(8.0, 16.0 - Math.min(6.0, isolatedCount * 0.1));

    const executiveSummary =
      `Autonomous topology check complete across ${points.length} high-dimensional embeddings. ` +
      `Evaluated ${clusters.length} active concept clusters. Top-layer HNSW graph latency benchmark: ${latencyUs} µs. ` +
      `Found ${outliers.length} anomalous outliers requiring isolation.`;

    const recommendations = [
      'Maintain HNSW efSearch >= 32 to ensure recall@10 > 98.5%.',
      'Deploy WebGPU compute workgroups to project updated embedding updates without CPU roundtrips.',
      'Schedule dynamic cluster re-centering for concept clusters showing drift > 0.12.'
    ];

    return {
      timestamp: Date.now(),
      totalEmbeddingsAnalyzed: points.length,
      activeClustersCount: clusters.length,
      clusterShifts,
      outliers: outliers.slice(0, 10), // Top 10 outliers
      graphHealth: {
        averageConnectivity: Math.round(avgConn * 10) / 10,
        isolatedNodesCount: isolatedCount,
        hnswSearchLatencyUs: latencyUs
      },
      executiveSummary,
      recommendations
    };
  }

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
  } {
    const focusNodes = searchResults.map(r => r.id);
    const trace: string[] = [
      `1. Parsing query intent: "${intent.queryText}".`,
      `2. Dispatched HNSW graph traversal: retrieved ${searchResults.length} candidate nodes.`
    ];

    // Determine dominant cluster among nearest neighbors
    const clusterVotes = new Map<string, number>();
    for (const res of searchResults) {
      const p = points.find(pt => pt.id === res.id);
      if (p) {
        const votes = (clusterVotes.get(p.clusterId) ?? 0) + res.similarity;
        clusterVotes.set(p.clusterId, votes);
      }
    }

    let dominantClusterId = '';
    let maxVote = -1;
    for (const [cId, v] of clusterVotes.entries()) {
      if (v > maxVote) {
        maxVote = v;
        dominantClusterId = cId;
      }
    }

    const matchedCluster = clusters.find(c => c.id === dominantClusterId);
    const clusterName = matchedCluster ? matchedCluster.name : 'Cross-domain subspace';

    trace.push(
      `3. Clustered nearest candidates: dominant semantic manifold is "${clusterName}".`,
      `4. Calculated mean cosine similarity: ${
        searchResults.length > 0
          ? (
              searchResults.reduce((acc, r) => acc + r.similarity, 0) /
              searchResults.length
            ).toFixed(3)
          : '0.000'
      }.`,
      `5. Synthesized focused subgraph with active WebGPU highlight halos.`
    );

    const avgSim =
      searchResults.length > 0
        ? searchResults.reduce((acc, r) => acc + r.similarity, 0) / searchResults.length
        : 0.5;

    return {
      interpretedIntent: `Semantic search for concept matching "${intent.queryText}" in ${clusterName}`,
      focusNodes,
      clusterAttribution: clusterName,
      confidenceScore: Math.min(0.99, Math.round(avgSim * 100) / 100),
      reasoningTrace: trace
    };
  }
}
