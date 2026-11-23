import { Cluster } from '../../domain/models/Cluster';

export interface ControlPanelCallbacks {
  onSimParamsChange: (params: { repulsion: number; spring: number; damping: number }) => void;
  onVectorCountChange: (count: number) => void;
  onRunAgentAnalysis: () => void;
  onResetCamera: () => void;
}

export class ControlPanel {
  private element: HTMLElement;
  private callbacks: ControlPanelCallbacks;
  private legendContainer!: HTMLElement;

  constructor(callbacks: ControlPanelCallbacks) {
    this.callbacks = callbacks;
    this.element = document.createElement('div');
    this.element.id = 'control-panel';
    this.element.className = 'glass-panel';
    this.render();
  }

  getElement(): HTMLElement {
    return this.element;
  }

  private render(): void {
    this.element.innerHTML = `
      <div class="section-title">Vector Space Controls</div>
      
      <div class="control-group">
        <div class="control-label">
          <span>Active Embeddings</span>
          <span id="label-vec-count">3,000</span>
        </div>
        <input type="range" id="slider-vec-count" class="range-slider" min="500" max="10000" step="500" value="3000" />
      </div>

      <div class="control-group">
        <div class="control-label">
          <span>Repulsion Constant</span>
          <span id="label-repulsion">2.5</span>
        </div>
        <input type="range" id="slider-repulsion" class="range-slider" min="0.5" max="6.0" step="0.1" value="2.5" />
      </div>

      <div class="control-group">
        <div class="control-label">
          <span>Spring Attraction</span>
          <span id="label-spring">0.12</span>
        </div>
        <input type="range" id="slider-spring" class="range-slider" min="0.01" max="0.5" step="0.01" value="0.12" />
      </div>

      <button id="btn-agent-drift" class="btn-primary">
        <span>🤖 Run Agent Drift Analysis</span>
      </button>

      <button id="btn-reset-cam" class="btn-secondary">
        Reset Camera View
      </button>

      <div class="section-title" style="margin-top: 6px;">Semantic Clusters</div>
      <div id="cluster-legend" class="cluster-legend"></div>
    `;

    this.legendContainer = this.element.querySelector('#cluster-legend')!;

    const sliderCount = this.element.querySelector('#slider-vec-count') as HTMLInputElement;
    const labelCount = this.element.querySelector('#label-vec-count')!;
    sliderCount.addEventListener('input', () => {
      const val = parseInt(sliderCount.value, 10);
      labelCount.textContent = val.toLocaleString();
      this.callbacks.onVectorCountChange(val);
    });

    const sliderRep = this.element.querySelector('#slider-repulsion') as HTMLInputElement;
    const labelRep = this.element.querySelector('#label-repulsion')!;
    const sliderSpr = this.element.querySelector('#slider-spring') as HTMLInputElement;
    const labelSpr = this.element.querySelector('#label-spring')!;

    const emitSim = () => {
      const rep = parseFloat(sliderRep.value);
      const spr = parseFloat(sliderSpr.value);
      labelRep.textContent = rep.toFixed(1);
      labelSpr.textContent = spr.toFixed(2);
      this.callbacks.onSimParamsChange({ repulsion: rep, spring: spr, damping: 0.92 });
    };

    sliderRep.addEventListener('input', emitSim);
    sliderSpr.addEventListener('input', emitSim);

    const btnAgent = this.element.querySelector('#btn-agent-drift')!;
    btnAgent.addEventListener('click', () => this.callbacks.onRunAgentAnalysis());

    const btnReset = this.element.querySelector('#btn-reset-cam')!;
    btnReset.addEventListener('click', () => this.callbacks.onResetCamera());
  }

  setClusters(clusters: Cluster[]): void {
    this.legendContainer.innerHTML = '';
    for (const c of clusters) {
      const item = document.createElement('div');
      item.className = 'legend-item';
      const r = Math.floor(c.color[0] * 255);
      const g = Math.floor(c.color[1] * 255);
      const b = Math.floor(c.color[2] * 255);
      item.innerHTML = `
        <span class="color-dot" style="background: rgb(${r}, ${g}, ${b})"></span>
        <span title="${c.tags.join(', ')}">${c.name}</span>
      `;
      this.legendContainer.appendChild(item);
    }
  }
}
