import { IComputeEngine, ComputeSimulationParams } from '../../domain/ports/IComputeEngine';
import { Vector } from '../../domain/models/Vector';

/**
 * CPU Fallback Compute Engine.
 * Provides bit-compatible dimensionality reduction and force-directed simulation
 * when hardware WebGPU is unavailable (e.g. Node.js CI, non-WebGPU browsers).
 */
export class FallbackComputeEngine implements IComputeEngine {
  readonly isHardwareAccelerated: boolean = false;
  private projectionMatrix: Float32Array | null = null;
  private velocities: Float32Array | null = null;

  async initialize(maxParticles: number): Promise<void> {
    this.velocities = new Float32Array(maxParticles * 3);
  }

  async projectTo3D(vectors: Vector[]): Promise<Float32Array> {
    if (vectors.length === 0) return new Float32Array(0);

    const dim = vectors[0].dimension;
    const count = vectors.length;

    // Deterministic pseudo-random orthogonal projection matrix 3 x dim
    if (!this.projectionMatrix || this.projectionMatrix.length !== 3 * dim) {
      this.projectionMatrix = new Float32Array(3 * dim);
      let seed = 12345;
      const pseudoRandom = () => {
        seed = (seed * 1664525 + 1013904223) % 4294967296;
        return seed / 4294967296 * 2 - 1;
      };

      for (let i = 0; i < 3 * dim; i++) {
        this.projectionMatrix[i] = pseudoRandom();
      }

      // Modified Gram-Schmidt orthonormalization across the 3 projection rows
      // Guarantees an orthonormal 3 x dim basis (Q * Q^T = I_3) for unbiased 3D projection
      const basisCount = Math.min(3, dim);
      for (let r = 0; r < 3; r++) {
        const rowOffset = r * dim;

        for (let prev = 0; prev < r; prev++) {
          const prevOffset = prev * dim;
          let dot = 0;
          for (let d = 0; d < dim; d++) {
            dot += this.projectionMatrix[rowOffset + d] * this.projectionMatrix[prevOffset + d];
          }
          for (let d = 0; d < dim; d++) {
            this.projectionMatrix[rowOffset + d] -= dot * this.projectionMatrix[prevOffset + d];
          }
        }

        let norm = 0;
        for (let d = 0; d < dim; d++) {
          const val = this.projectionMatrix[rowOffset + d];
          norm += val * val;
        }

        if (norm < 1e-8 && r < basisCount) {
          // Deterministic canonical fallback if a pseudo-random row is linearly dependent
          for (let d = 0; d < dim; d++) {
            this.projectionMatrix[rowOffset + d] = d === r ? 1 : 0;
          }
          for (let prev = 0; prev < r; prev++) {
            const prevOffset = prev * dim;
            let dot = 0;
            for (let d = 0; d < dim; d++) {
              dot += this.projectionMatrix[rowOffset + d] * this.projectionMatrix[prevOffset + d];
            }
            for (let d = 0; d < dim; d++) {
              this.projectionMatrix[rowOffset + d] -= dot * this.projectionMatrix[prevOffset + d];
            }
          }
          norm = 0;
          for (let d = 0; d < dim; d++) {
            const val = this.projectionMatrix[rowOffset + d];
            norm += val * val;
          }
        }

        const inv = norm > 0 ? 1 / Math.sqrt(norm) : 0;
        for (let d = 0; d < dim; d++) {
          this.projectionMatrix[rowOffset + d] *= inv;
        }
      }
    }

    const out = new Float32Array(count * 3);
    const scale = 30.0;

    for (let v = 0; v < count; v++) {
      const vec = vectors[v].values;
      let x = 0, y = 0, z = 0;
      for (let d = 0; d < dim; d++) {
        const val = vec[d];
        x += val * this.projectionMatrix[0 * dim + d];
        y += val * this.projectionMatrix[1 * dim + d];
        z += val * this.projectionMatrix[2 * dim + d];
      }
      out[v * 3] = x * scale;
      out[v * 3 + 1] = y * scale;
      out[v * 3 + 2] = z * scale;
    }

    return out;
  }

  async stepForceLayout(
    positions: Float32Array,
    clusterCentroids: Float32Array,
    clusterIndices: Uint32Array,
    params: ComputeSimulationParams
  ): Promise<Float32Array> {
    const numParticles = clusterIndices.length;
    if (numParticles === 0 || params.dt <= 0) return positions;
    if (positions.length < numParticles * 3) {
      throw new Error(
        `Positions buffer length (${positions.length}) is smaller than required (${numParticles * 3})`
      );
    }

    if (!this.velocities || this.velocities.length < numParticles * 3) {
      this.velocities = new Float32Array(numParticles * 3);
    }

    const outPositions = new Float32Array(positions);
    const numClusters = clusterCentroids.length / 3;

    // Simulation step
    for (let i = 0; i < numParticles; i++) {
      const idx = i * 3;
      const px = positions[idx];
      const py = positions[idx + 1];
      const pz = positions[idx + 2];

      let fx = 0, fy = 0, fz = 0;

      // 1. Cluster attraction
      const cIdx = clusterIndices[i];
      if (cIdx < numClusters) {
        const cOffset = cIdx * 3;
        const cx = clusterCentroids[cOffset];
        const cy = clusterCentroids[cOffset + 1];
        const cz = clusterCentroids[cOffset + 2];

        const dx = cx - px;
        const dy = cy - py;
        const dz = cz - pz;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.001) {
          const invDist = 1 / dist;
          const spring = dist * params.springConstant;
          fx += dx * invDist * spring;
          fy += dy * invDist * spring;
          fz += dz * invDist * spring;
        }
      }

      // 2. Repulsion from sampled sample points (approximate N-body for CPU speed)
      const sampleStride = Math.max(1, Math.floor(numParticles / 64));
      for (let j = 0; j < numParticles; j += sampleStride) {
        if (i === j) continue;
        const jdx = j * 3;
        const ox = positions[jdx];
        const oy = positions[jdx + 1];
        const oz = positions[jdx + 2];

        const deltaX = px - ox;
        const deltaY = py - oy;
        const deltaZ = pz - oz;
        const distSq = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ + 0.1;
        const dist = Math.sqrt(distSq);
        const repMag = (params.repulsionConstant * sampleStride) / distSq;

        fx += (deltaX / dist) * repMag;
        fy += (deltaY / dist) * repMag;
        fz += (deltaZ / dist) * repMag;
      }

      // 3. Central gravity
      const distFromCenter = Math.sqrt(px * px + py * py + pz * pz);
      if (distFromCenter > 0.1) {
        const invC = 1 / distFromCenter;
        fx -= px * invC * (distFromCenter * 0.02);
        fy -= py * invC * (distFromCenter * 0.02);
        fz -= pz * invC * (distFromCenter * 0.02);
      }

      // 4. Semi-implicit Euler integration
      let vx = (this.velocities[idx] + fx * params.dt) * params.damping;
      let vy = (this.velocities[idx + 1] + fy * params.dt) * params.damping;
      let vz = (this.velocities[idx + 2] + fz * params.dt) * params.damping;

      const speed = Math.sqrt(vx * vx + vy * vy + vz * vz);
      if (speed > params.maxVelocity) {
        const invSpeed = params.maxVelocity / speed;
        vx *= invSpeed;
        vy *= invSpeed;
        vz *= invSpeed;
      }

      this.velocities[idx] = vx;
      this.velocities[idx + 1] = vy;
      this.velocities[idx + 2] = vz;

      outPositions[idx] = px + vx * params.dt;
      outPositions[idx + 1] = py + vy * params.dt;
      outPositions[idx + 2] = pz + vz * params.dt;
    }

    return outPositions;
  }

  dispose(): void {
    this.projectionMatrix = null;
    this.velocities = null;
  }
}
