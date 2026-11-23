export interface CameraState {
  position: [number, number, number];
  target: [number, number, number];
  up: [number, number, number];
  fovDegrees: number;
  near: number;
  far: number;
}

export interface IRenderEngine {
  initialize(canvas: HTMLCanvasElement): Promise<void>;
  updateBuffers(
    positions: Float32Array,
    colors: Float32Array,
    pointSizes: Float32Array,
    highlightMask?: Uint8Array
  ): void;
  render(camera: CameraState): void;
  resize(width: number, height: number): void;
  dispose(): void;
}
