import { Vector } from '../../domain/models/Vector';
import { EmbeddingPoint } from '../../domain/models/EmbeddingPoint';
import { Cluster } from '../../domain/models/Cluster';

export interface ClusterDefinition {
  id: string;
  name: string;
  color: [number, number, number];
  tags: string[];
  centroidBase: number[];
}

export class SyntheticEmbeddingGenerator {
  static readonly CLUSTERS: ClusterDefinition[] = [
    {
      id: 'cluster-reasoning',
      name: 'Deep Reasoning & Test-Time Compute',
      color: [0.85, 0.25, 0.95], // Bright Magenta
      tags: ['o3-mini', 'Chain-of-Thought', 'MCTS', 'AlphaProof', 'Self-Reflection'],
      centroidBase: [0.8, 0.1, 0.2, 0.6, -0.4, 0.5, 0.1, -0.7]
    },
    {
      id: 'cluster-edge-slm',
      name: 'Edge SLMs & On-Device Inference',
      color: [0.1, 0.85, 0.8], // Cyan
      tags: ['Llama-3.2-1B', 'Phi-3.5', 'Wasm', 'INT4 Quantization', 'Mobile-NPU'],
      centroidBase: [-0.6, 0.7, 0.3, 0.1, 0.8, -0.2, 0.4, 0.2]
    },
    {
      id: 'cluster-agentic',
      name: 'Autonomous Multi-Agent Systems',
      color: [0.95, 0.6, 0.1], // Amber Orange
      tags: ['MCP Protocol', 'ReAct Loop', 'Tool Use', 'Supervisor Mesh', 'Shared Memory'],
      centroidBase: [0.3, -0.7, 0.8, 0.2, -0.1, 0.6, -0.5, 0.4]
    },
    {
      id: 'cluster-webgpu',
      name: 'WebGPU & Native Compute Shaders',
      color: [0.2, 0.95, 0.4], // Neon Green
      tags: ['WGSL', 'Compute Pipeline', 'Instancing', 'Parallel Reductions', 'Direct-to-Screen'],
      centroidBase: [-0.4, -0.5, -0.7, 0.8, 0.3, 0.1, 0.7, -0.3]
    },
    {
      id: 'cluster-distributed',
      name: 'Distributed Consensus & Storage',
      color: [0.3, 0.5, 0.98], // Royal Blue
      tags: ['Raft', 'Paxos', 'Vector Clocks', 'CRDTs', 'Partition Tolerance', 'Kafka'],
      centroidBase: [0.1, 0.6, -0.6, -0.4, -0.7, -0.5, 0.2, 0.8]
    },
    {
      id: 'cluster-security',
      name: 'Cybersecurity & Aegis Sentinels',
      color: [0.95, 0.2, 0.3], // Crimson Red
      tags: ['Prompt Injection', 'Shannon Entropy', 'eBPF', 'Zero-Trust', 'Formal Verification'],
      centroidBase: [-0.7, -0.2, 0.1, -0.6, 0.5, -0.8, -0.4, -0.1]
    }
  ];

  /**
   * Generates a dataset of synthetic embeddings with realistic cluster variance.
   */
  static generateDataset(
    totalPoints: number,
    dimension: number = 64,
    noiseRatio: number = 0.05
  ): { points: EmbeddingPoint[]; clusters: Cluster[] } {
    const clusters: Cluster[] = this.CLUSTERS.map(
      def =>
        new Cluster({
          id: def.id,
          name: def.name,
          color: def.color,
          tags: def.tags
        })
    );

    const clusterCount = this.CLUSTERS.length;
    const pointsPerCluster = Math.floor(totalPoints / clusterCount);
    const points: EmbeddingPoint[] = [];

    // Expand base centroids to target dimension
    const expandedCentroids: Vector[] = this.CLUSTERS.map(def => {
      const arr = new Float32Array(dimension);
      const base = def.centroidBase;
      for (let d = 0; d < dimension; d++) {
        arr[d] = base[d % base.length] * Math.cos(d * 0.15) + Math.sin(d * 0.3) * 0.2;
      }
      return new Vector(arr).normalize();
    });

    let pointIndex = 0;

    for (let c = 0; c < clusterCount; c++) {
      const def = this.CLUSTERS[c];
      const centroid = expandedCentroids[c];
      const count = c === clusterCount - 1 ? totalPoints - pointIndex : pointsPerCluster;

      for (let p = 0; p < count; p++) {
        const jitter = new Float32Array(dimension);
        const spread = 0.25;

        for (let d = 0; d < dimension; d++) {
          // Box-Muller Gaussian jitter
          const u1 = Math.max(0.0001, Math.random());
          const u2 = Math.random();
          const gaussian = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
          jitter[d] = centroid.values[d] + gaussian * spread;
        }

        const vec = new Vector(jitter).normalize();
        const tag = def.tags[p % def.tags.length];

        points.push(
          new EmbeddingPoint({
            id: `node-${pointIndex}`,
            label: `${tag} #${pointIndex + 1}`,
            vector: vec,
            clusterId: def.id,
            clusterColor: def.color,
            metadata: {
              clusterName: def.name,
              semanticDomain: def.tags[0],
              confidence: 0.92 + Math.random() * 0.08
            }
          })
        );

        pointIndex++;
      }
    }

    // Add outliers / semantic noise
    const outlierCount = Math.floor(totalPoints * noiseRatio);
    for (let o = 0; o < outlierCount; o++) {
      const randVec = Vector.random(dimension).normalize();
      points.push(
        new EmbeddingPoint({
          id: `outlier-${o}`,
          label: `Unassigned Outlier #${o + 1}`,
          vector: randVec,
          clusterId: 'cluster-outlier',
          clusterColor: [0.7, 0.7, 0.7],
          metadata: {
            isOutlier: true,
            anomalyScore: 0.85 + Math.random() * 0.14
          }
        })
      );
    }

    return { points, clusters };
  }
}
