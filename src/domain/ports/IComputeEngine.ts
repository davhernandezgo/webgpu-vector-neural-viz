import { Vector } from '../models/Vector';

export interface ComputeSimulationParams {
  repulsionConstant: number;
  springConstant: number;
  damping: number;
  maxVelocity: number;
  dt: number;
}

export interface IComputeEngine {
  readonly isHardwareAccelerated: boolean;
  initialize(maxParticles: number): Promise<void>;
  
  /**
   * Projects high-dimensional vectors to 3D Cartesian space.
   */
  projectTo3D(vectors: Vector[]): Promise<Float32Array>;

  /**
   * Runs an iterative force-directed N-body simulation step on positions.
   * Returns updated 3D positions array [x0, y0, z0, x1, y1, z1, ...]
   */
  stepForceLayout(
    positions: Float32Array,
    clusterCentroids: Float32Array,
    clusterIndices: Uint32Array,
    params: ComputeSimulationParams
  ): Promise<Float32Array>;

  dispose(): void;
}
