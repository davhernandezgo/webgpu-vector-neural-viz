export interface HUDMetrics {
  fps: number;
  totalVectors: number;
  activeClusters: number;
  hnswLatencyUs: number;
  isWebGPU: boolean;
}

export class HUD {
  private element: HTMLElement;
  private fpsVal!: HTMLElement;
  private vectorsVal!: HTMLElement;
  private clustersVal!: HTMLElement;
  private latencyVal!: HTMLElement;
  private badgeGpu!: HTMLElement;

  constructor() {
    this.element = document.createElement('div');
    this.element.id = 'hud-header';
    this.element.className = 'glass-panel';
    this.render();
  }

  getElement(): HTMLElement {
    return this.element;
  }

  private render(): void {
    this.element.innerHTML = `
      <div class="title-row">
        <h1>WebGPU Vector Neural Viz</h1>
        <span id="badge-gpu" class="badge-gpu">Detecting...</span>
      </div>
      <div class="metrics-strip">
        <div class="metric-box">
          <span class="metric-label">FPS</span>
          <span id="metric-fps" class="metric-val">60</span>
        </div>
        <div class="metric-box">
          <span class="metric-label">VECTORS</span>
          <span id="metric-vectors" class="metric-val">0</span>
        </div>
        <div class="metric-box">
          <span class="metric-label">CLUSTERS</span>
          <span id="metric-clusters" class="metric-val">0</span>
        </div>
        <div class="metric-box">
          <span class="metric-label">HNSW ANN</span>
          <span id="metric-latency" class="metric-val">0 µs</span>
        </div>
      </div>
    `;

    this.fpsVal = this.element.querySelector('#metric-fps')!;
    this.vectorsVal = this.element.querySelector('#metric-vectors')!;
    this.clustersVal = this.element.querySelector('#metric-clusters')!;
    this.latencyVal = this.element.querySelector('#metric-latency')!;
    this.badgeGpu = this.element.querySelector('#badge-gpu')!;
  }

  update(metrics: HUDMetrics): void {
    this.fpsVal.textContent = Math.round(metrics.fps).toString();
    this.vectorsVal.textContent = metrics.totalVectors.toLocaleString();
    this.clustersVal.textContent = metrics.activeClusters.toString();
    this.latencyVal.textContent = `${metrics.hnswLatencyUs} µs`;

    if (metrics.isWebGPU) {
      this.badgeGpu.textContent = 'WebGPU Native (WGSL)';
      this.badgeGpu.style.color = '#00ff87';
      this.badgeGpu.style.borderColor = 'rgba(0, 255, 135, 0.4)';
    } else {
      this.badgeGpu.textContent = 'CPU SIMD Fallback';
      this.badgeGpu.style.color = '#00f2fe';
      this.badgeGpu.style.borderColor = 'rgba(0, 242, 254, 0.4)';
    }
  }
}
