/**
 * WGSL Compute Shader for High-Performance N-Body & Cluster Force Simulation.
 * Dispatched across GPU Workgroups with shared-memory tiling for linear memory bandwidth.
 */
export const FORCE_LAYOUT_WGSL = /* wgsl */ `
struct SimulationParams {
  repulsionConstant: f32,
  springConstant: f32,
  damping: f32,
  maxVelocity: f32,
  dt: f32,
  numParticles: u32,
  numClusters: u32,
  padding: u32,
};

@group(0) @binding(0) var<uniform> params: SimulationParams;
@group(0) @binding(1) var<storage, read> inPositions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> inOutVelocities: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outPositions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> clusterCentroids: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> clusterIndices: array<u32>;

const WORKGROUP_SIZE: u32 = 64u;
var<workgroup> tilePositions: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
  let index = global_id.x;
  if (index >= params.numParticles) {
    return;
  }

  let myPos = inPositions[index].xyz;
  var myVel = inOutVelocities[index].xyz;
  let myClusterIdx = clusterIndices[index];

  var netForce = vec3<f32>(0.0, 0.0, 0.0);

  // 1. Attractive force towards designated cluster centroid
  if (myClusterIdx < params.numClusters) {
    let centroid = clusterCentroids[myClusterIdx].xyz;
    let toCentroid = centroid - myPos;
    let distToCentroid = length(toCentroid);
    if (distToCentroid > 0.001) {
      netForce += normalize(toCentroid) * (distToCentroid * params.springConstant);
    }
  }

  // 2. Repulsive N-body forces tiled through shared workgroup memory
  let numTiles = (params.numParticles + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;

  for (var t = 0u; t < numTiles; t = t + 1u) {
    let loadIdx = t * WORKGROUP_SIZE + local_id.x;
    if (loadIdx < params.numParticles) {
      tilePositions[local_id.x] = inPositions[loadIdx];
    } else {
      tilePositions[local_id.x] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    workgroupBarrier();

    let tileLimit = min(WORKGROUP_SIZE, params.numParticles - t * WORKGROUP_SIZE);
    for (var j = 0u; j < tileLimit; j = j + 1u) {
      let otherIdx = t * WORKGROUP_SIZE + j;
      if (otherIdx != index) {
        let otherPos = tilePositions[j].xyz;
        let delta = myPos - otherPos;
        let distSq = dot(delta, delta) + 0.1; // Epsilon to prevent singularity
        let dist = sqrt(distSq);
        let repForceMag = params.repulsionConstant / distSq;
        netForce += (delta / dist) * repForceMag;
      }
    }

    workgroupBarrier();
  }

  // 3. Central gravity attractor to keep point cloud bounded
  let distFromOrigin = length(myPos);
  if (distFromOrigin > 0.1) {
    netForce -= normalize(myPos) * (distFromOrigin * 0.02);
  }

  // 4. Numerical integration: Semi-implicit Euler
  myVel = (myVel + netForce * params.dt) * params.damping;
  let speed = length(myVel);
  if (speed > params.maxVelocity) {
    myVel = (myVel / speed) * params.maxVelocity;
  }

  let newPos = myPos + myVel * params.dt;

  // Write outputs
  inOutVelocities[index] = vec4<f32>(myVel, 0.0);
  outPositions[index] = vec4<f32>(newPos, 1.0);
}
`;
