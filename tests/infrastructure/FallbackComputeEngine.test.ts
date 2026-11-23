import { describe, it, expect, beforeEach } from 'vitest';
import { FallbackComputeEngine } from '../../src/infrastructure/webgpu/FallbackComputeEngine';
import { Vector } from '../../src/domain/models/Vector';

describe('FallbackComputeEngine Infrastructure', () => {
  let engine: FallbackComputeEngine;

  beforeEach(async () => {
    engine = new FallbackComputeEngine();
    await engine.initialize(100);
  });

  it('should project high-dimensional vectors to 3D positions', async () => {
    const vectors = [
      Vector.random(64).normalize(),
      Vector.random(64).normalize(),
      Vector.random(64).normalize()
    ];

    const pos = await engine.projectTo3D(vectors);
    expect(pos.length).toBe(9); // 3 vectors * 3 coordinates (x, y, z)
    expect(Number.isFinite(pos[0])).toBe(true);
    expect(Number.isFinite(pos[1])).toBe(true);
    expect(Number.isFinite(pos[2])).toBe(true);
  });

  it('should step force layout simulation and update coordinates', async () => {
    const initialPositions = new Float32Array([
      1.0, 1.0, 1.0,
      -1.0, -1.0, -1.0
    ]);
    const centroids = new Float32Array([0.0, 0.0, 0.0]);
    const clusterIndices = new Uint32Array([0, 0]);

    const updated = await engine.stepForceLayout(
      initialPositions,
      centroids,
      clusterIndices,
      {
        repulsionConstant: 2.0,
        springConstant: 0.1,
        damping: 0.9,
        maxVelocity: 5.0,
        dt: 0.016
      }
    );

    expect(updated.length).toBe(6);
    // Positions should have moved due to spring/repulsion dynamics
    expect(updated[0]).not.toBe(1.0);
    expect(Number.isFinite(updated[0])).toBe(true);
  });
});
