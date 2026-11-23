import { IComputeEngine, ComputeSimulationParams } from '../../domain/ports/IComputeEngine';
import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';

export interface LayoutStepRequest {
  points: EmbeddingPoint[];
  clusters: Cluster[];
  positions: Float32Array;
  params: ComputeSimulationParams;
}

export class ProjectDimensionsUseCase {
  constructor(private readonly computeEngine: IComputeEngine) {}

  async stepSimulation(request: LayoutStepRequest): Promise<Float32Array> {
    const { points, clusters, positions, params } = request;
    const numPoints = points.length;

    if (numPoints === 0) {
      return positions;
    }

    // Build cluster centroids buffer (3 floats per cluster)
    // and clusterIndices buffer (1 uint32 per point)
    const clusterIdMap = new Map<string, number>();
    const centroidCoords = new Float32Array(clusters.length * 3);

    for (let c = 0; c < clusters.length; c++) {
      const cluster = clusters[c];
      clusterIdMap.set(cluster.id, c);
      // Average 3D coordinates of points belonging to this cluster
      let sumX = 0, sumY = 0, sumZ = 0, count = 0;
      for (let p = 0; p < numPoints; p++) {
        if (points[p].clusterId === cluster.id) {
          const idx = p * 3;
          sumX += positions[idx];
          sumY += positions[idx + 1];
          sumZ += positions[idx + 2];
          count++;
        }
      }
      if (count > 0) {
        const inv = 1 / count;
        centroidCoords[c * 3] = sumX * inv;
        centroidCoords[c * 3 + 1] = sumY * inv;
        centroidCoords[c * 3 + 2] = sumZ * inv;
      }
    }

    const clusterIndices = new Uint32Array(numPoints);
    for (let p = 0; p < numPoints; p++) {
      const cIdx = clusterIdMap.get(points[p].clusterId) ?? 0;
      clusterIndices[p] = cIdx;
    }

    const updatedPositions = await this.computeEngine.stepForceLayout(
      positions,
      centroidCoords,
      clusterIndices,
      params
    );

    // Update in-memory points
    for (let p = 0; p < numPoints; p++) {
      const idx = p * 3;
      points[p].setProjectedPosition(
        updatedPositions[idx],
        updatedPositions[idx + 1],
        updatedPositions[idx + 2]
      );
    }

    return updatedPositions;
  }
}
