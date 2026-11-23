import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { IVectorIndex } from '../../domain/ports/IVectorIndex';
import { IComputeEngine } from '../../domain/ports/IComputeEngine';
import { Cluster } from '../../domain/models/Cluster';
import { VectorInvariants } from '../../domain/invariants/VectorInvariants';

export interface IndexEmbeddingsRequest {
  points: EmbeddingPoint[];
  clusters: Cluster[];
}

export interface IndexEmbeddingsResponse {
  indexedCount: number;
  positions3D: Float32Array;
  elapsedMs: number;
}

export class IndexEmbeddingsUseCase {
  constructor(
    private readonly vectorIndex: IVectorIndex,
    private readonly computeEngine: IComputeEngine
  ) {}

  async execute(request: IndexEmbeddingsRequest): Promise<IndexEmbeddingsResponse> {
    const startTime = performance.now();
    const { points, clusters } = request;

    if (points.length === 0) {
      return {
        indexedCount: 0,
        positions3D: new Float32Array(0),
        elapsedMs: 0
      };
    }

    // Verify invariants
    VectorInvariants.assertFiniteNumbers(points[0].vector);

    // 1. Ingest into HNSW graph index
    const batch = points.map(p => ({ id: p.id, vector: p.vector }));
    this.vectorIndex.insertBatch(batch);

    // 2. Compute 3D initial projection via ComputeEngine
    const vectors = points.map(p => p.vector);
    const positions3D = await this.computeEngine.projectTo3D(vectors);

    // 3. Assign 3D positions back to points
    for (let i = 0; i < points.length; i++) {
      const idx = i * 3;
      points[i].setProjectedPosition(
        positions3D[idx],
        positions3D[idx + 1],
        positions3D[idx + 2]
      );
    }

    // 4. Update cluster centroids
    for (const cluster of clusters) {
      const clusterPoints = points
        .filter(p => p.clusterId === cluster.id)
        .map(p => p.vector);
      if (clusterPoints.length > 0) {
        cluster.updateCentroid(clusterPoints);
      }
    }

    const elapsedMs = performance.now() - startTime;
    return {
      indexedCount: points.length,
      positions3D,
      elapsedMs
    };
  }
}
