import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';

export interface ClusterStatistics {
  clusterId: string;
  name: string;
  pointCount: number;
  variance: number;
  density: number;
}

export class DetectClustersUseCase {
  execute(points: EmbeddingPoint[], clusters: Cluster[]): ClusterStatistics[] {
    const stats: ClusterStatistics[] = [];

    for (const cluster of clusters) {
      const clusterPoints = points.filter(p => p.clusterId === cluster.id);
      cluster.updateCentroid(clusterPoints.map(p => p.vector));

      // Density is points per unit variance (higher = more concentrated cluster)
      const density = cluster.variance > 0
        ? clusterPoints.length / (cluster.variance + 0.0001)
        : clusterPoints.length;

      stats.push({
        clusterId: cluster.id,
        name: cluster.name,
        pointCount: clusterPoints.length,
        variance: Math.round(cluster.variance * 1000) / 1000,
        density: Math.round(density * 100) / 100
      });
    }

    return stats;
  }
}
