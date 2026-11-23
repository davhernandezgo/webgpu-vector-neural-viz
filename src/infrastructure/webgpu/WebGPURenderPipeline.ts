import { IRenderEngine, CameraState } from '../../domain/ports/IRenderEngine';
import { WebGPUDeviceContext } from './WebGPUDeviceContext';
import { POINT_CLOUD_RENDER_WGSL } from './shaders/pointCloudRenderShader';
import { Mat4 } from '../math/Mat4';
import { Vec3 } from '../math/Vec3';

/**
 * High-Performance WebGPU Render Pipeline with Canvas 2D Fallback.
 * Renders instanced 3D point cloud billboard quads directly on the GPU.
 */
export class WebGPURenderPipeline implements IRenderEngine {
  private canvas: HTMLCanvasElement | null = null;
  private ctx2d: CanvasRenderingContext2D | null = null;
  private gpuContext: GPUCanvasContext | null = null;
  private deviceContext: WebGPUDeviceContext;
  private device: GPUDevice | null = null;
  private pipeline: GPURenderPipeline | null = null;

  private cameraBuffer: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;

  // Stored state for rendering
  private currentPositions: Float32Array = new Float32Array(0);
  private currentColors: Float32Array = new Float32Array(0);
  private currentPointSizes: Float32Array = new Float32Array(0);
  private currentHighlightMask: Uint8Array = new Uint8Array(0);

  private isWebGPUActive: boolean = false;

  constructor() {
    this.deviceContext = new WebGPUDeviceContext();
  }

  async initialize(canvas: HTMLCanvasElement): Promise<void> {
    this.canvas = canvas;

    if (WebGPUDeviceContext.isSupported()) {
      try {
        this.device = await this.deviceContext.initialize();
        this.gpuContext = canvas.getContext('webgpu') as GPUCanvasContext;

        if (this.gpuContext) {
          const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
          this.gpuContext.configure({
            device: this.device,
            format: presentationFormat,
            alphaMode: 'premultiplied'
          });

          const shaderModule = this.device.createShaderModule({
            label: 'PointCloudShader',
            code: POINT_CLOUD_RENDER_WGSL
          });

          this.cameraBuffer = this.device.createBuffer({
            size: 80, // mat4x4 (64 bytes) + vec4 (16 bytes)
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
          });

          this.pipeline = this.device.createRenderPipeline({
            label: 'PointCloudRenderPipeline',
            layout: 'auto',
            vertex: {
              module: shaderModule,
              entryPoint: 'vs_main'
            },
            fragment: {
              module: shaderModule,
              entryPoint: 'fs_main',
              targets: [
                {
                  format: presentationFormat,
                  blend: {
                    color: {
                      srcFactor: 'src-alpha',
                      dstFactor: 'one-minus-src-alpha',
                      operation: 'add'
                    },
                    alpha: {
                      srcFactor: 'one',
                      dstFactor: 'one-minus-src-alpha',
                      operation: 'add'
                    }
                  }
                }
              ]
            },
            primitive: {
              topology: 'triangle-list',
              cullMode: 'none'
            }
          });

          this.bindGroup = this.device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: this.cameraBuffer } }]
          });

          this.isWebGPUActive = true;
          return;
        }
      } catch {
        // Fall back to Canvas 2D
        this.isWebGPUActive = false;
      }
    }

    // 2D Fallback Context
    this.ctx2d = canvas.getContext('2d');
    this.isWebGPUActive = false;
  }

  updateBuffers(
    positions: Float32Array,
    colors: Float32Array,
    pointSizes: Float32Array,
    highlightMask?: Uint8Array
  ): void {
    this.currentPositions = positions;
    this.currentColors = colors;
    this.currentPointSizes = pointSizes;
    this.currentHighlightMask = highlightMask ?? new Uint8Array(positions.length / 3);
  }

  render(camera: CameraState): void {
    if (!this.canvas) return;

    const width = this.canvas.width;
    const height = this.canvas.height;
    if (width === 0 || height === 0) return;

    const aspect = width / height;
    const fovRad = (camera.fovDegrees * Math.PI) / 180;

    const projMat = Mat4.create().perspective(fovRad, aspect, camera.near, camera.far);
    const eye = Vec3.create(...camera.position);
    const target = Vec3.create(...camera.target);
    const up = Vec3.create(...camera.up);
    const viewMat = Mat4.create().lookAt(eye, target, up);
    const viewProj = Mat4.create().multiply(viewMat).multiply(projMat);

    // Render using WebGPU or Canvas 2D fallback
    if (this.isWebGPUActive && this.gpuContext && this.device && this.pipeline && this.bindGroup) {
      this.renderWebGPU(viewProj, camera);
    } else if (this.ctx2d) {
      this.renderCanvas2D(viewProj, camera);
    }
  }

  private renderWebGPU(viewProj: Mat4, camera: CameraState): void {
    if (!this.device || !this.gpuContext || !this.cameraBuffer || !this.pipeline || !this.bindGroup) {
      return;
    }

    // Write view projection matrix and camera position
    const cameraData = new Float32Array(20);
    cameraData.set(viewProj.elements, 0);
    cameraData[16] = camera.position[0];
    cameraData[17] = camera.position[1];
    cameraData[18] = camera.position[2];
    cameraData[19] = 1.0;
    this.device.queue.writeBuffer(this.cameraBuffer, 0, cameraData);

    const commandEncoder = this.device.createCommandEncoder();
    const textureView = this.gpuContext.getCurrentTexture().createView();

    const renderPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: textureView,
          clearValue: { r: 0.024, g: 0.035, b: 0.075, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store'
        }
      ]
    });

    renderPass.setPipeline(this.pipeline);
    renderPass.setBindGroup(0, this.bindGroup);
    const numPoints = this.currentPositions.length / 3;
    if (numPoints > 0) {
      renderPass.draw(6, numPoints, 0, 0);
    }
    renderPass.end();

    this.device.queue.submit([commandEncoder.finish()]);
  }

  private renderCanvas2D(viewProj: Mat4, camera: CameraState): void {
    if (!this.ctx2d || !this.canvas) return;
    const ctx = this.ctx2d;
    const w = this.canvas.width;
    const h = this.canvas.height;

    // Clear background
    ctx.fillStyle = '#060913';
    ctx.fillRect(0, 0, w, h);

    const numPoints = this.currentPositions.length / 3;
    if (numPoints === 0) return;

    const vp = viewProj.elements;
    const eye = camera.position;

    // Project points and sort by depth for correct visual ordering
    interface ProjectedNode {
      sx: number;
      sy: number;
      depth: number;
      r: number;
      g: number;
      b: number;
      size: number;
      highlight: boolean;
    }

    const projected: ProjectedNode[] = [];

    for (let i = 0; i < numPoints; i++) {
      const idx = i * 3;
      const x = this.currentPositions[idx];
      const y = this.currentPositions[idx + 1];
      const z = this.currentPositions[idx + 2];

      // Transform by ViewProjection Matrix
      const rw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (rw <= 0.1) continue; // Behind near plane

      const invW = 1.0 / rw;
      const rx = (vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) * invW;
      const ry = (vp[1] * x + vp[5] * y + vp[9] * z + vp[13]) * invW;
      const rz = (vp[2] * x + vp[6] * y + vp[10] * z + vp[14]) * invW;

      // Screen space conversion
      const sx = (rx * 0.5 + 0.5) * w;
      const sy = (-ry * 0.5 + 0.5) * h;

      const dx = x - eye[0];
      const dy = y - eye[1];
      const dz = z - eye[2];
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

      const baseSize = this.currentPointSizes[i] ?? 4.0;
      const size = Math.max(1.5, Math.min(18, (baseSize * 15) / Math.max(1, dist)));
      const isHigh = (this.currentHighlightMask[i] ?? 0) > 0;

      projected.push({
        sx,
        sy,
        depth: rz,
        r: Math.floor((this.currentColors[idx] ?? 0.5) * 255),
        g: Math.floor((this.currentColors[idx + 1] ?? 0.5) * 255),
        b: Math.floor((this.currentColors[idx + 2] ?? 0.5) * 255),
        size: isHigh ? size * 2.2 : size,
        highlight: isHigh
      });
    }

    // Depth sort: back to front
    projected.sort((a, b) => b.depth - a.depth);

    // Draw points
    for (let i = 0; i < projected.length; i++) {
      const p = projected[i];
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, p.size, 0, Math.PI * 2);

      if (p.highlight) {
        ctx.fillStyle = '#ffdf00';
        ctx.shadowColor = '#ffe600';
        ctx.shadowBlur = 12;
      } else {
        ctx.fillStyle = `rgba(${p.r}, ${p.g}, ${p.b}, 0.85)`;
        ctx.shadowBlur = 0;
      }
      ctx.fill();
    }
  }

  resize(width: number, height: number): void {
    if (this.canvas) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  dispose(): void {
    this.deviceContext.dispose();
    this.cameraBuffer?.destroy();
    this.cameraBuffer = null;
    this.pipeline = null;
    this.bindGroup = null;
    this.device = null;
    this.canvas = null;
    this.ctx2d = null;
  }
}
