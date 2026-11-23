import { CameraState } from '../../domain/ports/IRenderEngine';

export interface VisualizerCanvasCallbacks {
  onFrame: (camera: CameraState) => void;
  onResize: (w: number, h: number) => void;
}

export class VisualizerCanvas {
  private canvas: HTMLCanvasElement;
  private camera: CameraState;
  private callbacks: VisualizerCanvasCallbacks;
  private isDragging: boolean = false;
  private lastMouseX: number = 0;
  private lastMouseY: number = 0;
  private azimuth: number = 0.6;
  private elevation: number = 0.4;
  private distance: number = 65;
  private animationId: number = 0;

  constructor(callbacks: VisualizerCanvasCallbacks) {
    this.callbacks = callbacks;
    this.canvas = document.createElement('canvas');
    this.canvas.id = 'webgpu-canvas';

    this.camera = {
      position: [0, 0, 65],
      target: [0, 0, 0],
      up: [0, 1, 0],
      fovDegrees: 55,
      near: 0.1,
      far: 1000
    };

    this.setupInteractions();
    this.updateCameraOrbit();
  }

  getCanvas(): HTMLCanvasElement {
    return this.canvas;
  }

  getCamera(): CameraState {
    return this.camera;
  }

  resetCamera(): void {
    this.azimuth = 0.6;
    this.elevation = 0.4;
    this.distance = 65;
    this.updateCameraOrbit();
  }

  startLoop(): void {
    const loop = () => {
      // Gentle auto-rotation when not interacting
      if (!this.isDragging) {
        this.azimuth += 0.002;
        this.updateCameraOrbit();
      }
      this.callbacks.onFrame(this.camera);
      this.animationId = requestAnimationFrame(loop);
    };
    this.animationId = requestAnimationFrame(loop);
  }

  stopLoop(): void {
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
    }
  }

  private updateCameraOrbit(): void {
    const cosElev = Math.cos(this.elevation);
    const x = this.distance * Math.sin(this.azimuth) * cosElev;
    const y = this.distance * Math.sin(this.elevation);
    const z = this.distance * Math.cos(this.azimuth) * cosElev;

    this.camera.position = [x, y, z];
  }

  private setupInteractions(): void {
    this.canvas.addEventListener('mousedown', (e: MouseEvent) => {
      this.isDragging = true;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
    });

    window.addEventListener('mousemove', (e: MouseEvent) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastMouseX;
      const dy = e.clientY - this.lastMouseY;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;

      this.azimuth -= dx * 0.008;
      this.elevation = Math.max(-1.4, Math.min(1.4, this.elevation + dy * 0.008));
      this.updateCameraOrbit();
    });

    window.addEventListener('mouseup', () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener('wheel', (e: WheelEvent) => {
      e.preventDefault();
      this.distance = Math.max(15, Math.min(200, this.distance + e.deltaY * 0.05));
      this.updateCameraOrbit();
    }, { passive: false });

    const handleResize = () => {
      const dpr = window.devicePixelRatio || 1;
      const width = window.innerWidth;
      const height = window.innerHeight;
      this.canvas.width = width * dpr;
      this.canvas.height = height * dpr;
      this.canvas.style.width = `${width}px`;
      this.canvas.style.height = `${height}px`;
      this.callbacks.onResize(this.canvas.width, this.canvas.height);
    };

    window.addEventListener('resize', handleResize);
    setTimeout(handleResize, 0);
  }
}
