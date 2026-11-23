/**
 * WGSL Compute Shader for High-Dimensional Random Projection to 3D.
 * Performs parallel matrix-vector multiplication directly on the GPU.
 */
export const VECTOR_PROJECTION_WGSL = /* wgsl */ `
struct ProjectionParams {
  numVectors: u32,
  dimension: u32,
  scale: f32,
  padding: u32,
};

@group(0) @binding(0) var<uniform> params: ProjectionParams;
@group(0) @binding(1) var<storage, read> highDimVectors: array<f32>;
@group(0) @binding(2) var<storage, read> projectionMatrix: array<f32>; // 3 x dimension
@group(0) @binding(3) var<storage, read_write> projected3D: array<vec4<f32>>; // Output 3D points

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let vIndex = global_id.x;
  if (vIndex >= params.numVectors) {
    return;
  }

  let vectorOffset = vIndex * params.dimension;

  var x: f32 = 0.0;
  var y: f32 = 0.0;
  var z: f32 = 0.0;

  for (var d = 0u; d < params.dimension; d = d + 1u) {
    let val = highDimVectors[vectorOffset + d];
    x = x + val * projectionMatrix[0u * params.dimension + d];
    y = y + val * projectionMatrix[1u * params.dimension + d];
    z = z + val * projectionMatrix[2u * params.dimension + d];
  }

  projected3D[vIndex] = vec4<f32>(x * params.scale, y * params.scale, z * params.scale, 1.0);
}
`;
