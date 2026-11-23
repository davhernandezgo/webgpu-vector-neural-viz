/**
 * WGSL Vertex & Fragment Shaders for Instanced 3D Point Cloud Rendering.
 * Supports dynamic point sizing, cluster color mapping, halo glow, and camera perspective.
 */
export const POINT_CLOUD_RENDER_WGSL = /* wgsl */ `
struct CameraUniforms {
  viewProjection: mat4x4<f32>,
  cameraPosition: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniforms;

struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) color: vec3<f32>,
  @location(2) pointSize: f32,
  @location(3) isHighlighted: f32,
  @builtin(vertex_index) vertexIndex: u32,
};

struct VertexOutput {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) pointCoord: vec2<f32>,
  @location(2) isHighlighted: f32,
  @location(3) distToCamera: f32,
};

// Generates an instanced billboard quad for each vector point
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;

  // Quad corner offsets (-1 to +1)
  var quadOffsets = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );

  let quadCorner = quadOffsets[in.vertexIndex % 6u];
  let worldPos = in.position;
  let distToCam = length(camera.cameraPosition.xyz - worldPos);

  // Size attenuation with perspective distance
  var effectiveSize = in.pointSize / max(1.0, distToCam * 0.1);
  if (in.isHighlighted > 0.5) {
    effectiveSize = effectiveSize * 2.2;
  }

  // Camera billboard vectors
  let viewProj = camera.viewProjection;
  var centerClip = viewProj * vec4<f32>(worldPos, 1.0);

  // Offset corner in clip space
  let aspectCorrection = vec2<f32>(1.0, 1.0);
  centerClip.x += quadCorner.x * effectiveSize * 0.015 * centerClip.w;
  centerClip.y += quadCorner.y * effectiveSize * 0.015 * centerClip.w;

  out.clipPosition = centerClip;
  out.color = in.color;
  out.pointCoord = quadCorner;
  out.isHighlighted = in.isHighlighted;
  out.distToCamera = distToCam;

  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  // Distance from quad center to create a smooth circular point
  let distFromCenter = length(in.pointCoord);
  if (distFromCenter > 1.0) {
    discard;
  }

  // Soft anti-aliased edge falloff
  let alpha = smoothstep(1.0, 0.6, distFromCenter);

  var finalColor = in.color;

  // Add inner core brightness
  let core = smoothstep(0.4, 0.0, distFromCenter) * 0.4;
  finalColor += vec3<f32>(core, core, core);

  // Bright highlight glow for query search results
  if (in.isHighlighted > 0.5) {
    finalColor = mix(finalColor, vec3<f32>(1.0, 0.95, 0.3), 0.7);
    return vec4<f32>(finalColor, alpha * 0.95);
  }

  return vec4<f32>(finalColor, alpha * 0.85);
}
`;
