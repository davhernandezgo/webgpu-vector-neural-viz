import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';
import { Vector } from '../../domain/models/Vector';

export interface ClusterStatistics {
  clusterId: string;
  name: string;
  pointCount: number;
  variance: number;
  density: number;
}

export class DetectClustersUseCase {
  execute(points: EmbeddingPoint[], clusters: Cluster[]): ClusterStatistics[] {
    // Group vectors by clusterId in O(N) instead of scanning all points per cluster O(N * C)
    const groupedVectors = new Map<string, Vector[]>();
    for (const point of points) {
      let bucket = groupedVectors.get(point.clusterId);
      if (!bucket) {
        bucket = [];
        groupedVectors.set(point.clusterId, bucket);
      }
      bucket.push(point.vector);
    }

    const stats: ClusterStatistics[] = [];
    for (const cluster of clusters) {
      const clusterVectors = groupedVectors.get(cluster.id) ?? [];
      cluster.updateCentroid(clusterVectors);

      // Density is points per unit variance (higher = more concentrated cluster)
      const density = cluster.variance > 0
        ? clusterVectors.length / (cluster.variance + 0.0001)
        : clusterVectors.length;

      stats.push({
        clusterId: cluster.id,
        name: cluster.name,
        pointCount: clusterVectors.length,
        variance: Math.round(cluster.variance * 1000) / 1000,
        density: Math.round(density * 100) / 100
      });
    }

    return stats;
  }
}
