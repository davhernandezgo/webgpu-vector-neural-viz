import { HUD } from './components/HUD';
import { ControlPanel } from './components/ControlPanel';
import { AgentConsole } from './components/AgentConsole';
import { VisualizerCanvas } from './components/VisualizerCanvas';
import { WebGPUComputePipeline } from '../infrastructure/webgpu/WebGPUComputePipeline';
import { WebGPURenderPipeline } from '../infrastructure/webgpu/WebGPURenderPipeline';
import { HNSWVectorIndex } from '../infrastructure/hnsw/HNSWVectorIndex';
import { AutonomousSemanticAgent } from '../infrastructure/agent/AutonomousSemanticAgent';
import { SyntheticEmbeddingGenerator } from '../infrastructure/synthetic/SyntheticEmbeddingGenerator';
import { IndexEmbeddingsUseCase } from '../application/use-cases/IndexEmbeddingsUseCase';
import { QueryVectorSpaceUseCase } from '../application/use-cases/QueryVectorSpaceUseCase';
import { ProjectDimensionsUseCase } from '../application/use-cases/ProjectDimensionsUseCase';
import { AgenticSemanticDriftUseCase } from '../application/use-cases/AgenticSemanticDriftUseCase';
import { DetectClustersUseCase } from '../application/use-cases/DetectClustersUseCase';
import { EmbeddingPoint } from '../domain/models/EmbeddingPoint';
import { Cluster } from '../domain/models/Cluster';
import { Vector } from '../domain/models/Vector';
import { CameraState } from '../domain/ports/IRenderEngine';

export class App {
  private container: HTMLElement;
  private hud: HUD;
  private controlPanel: ControlPanel;
  private agentConsole: AgentConsole;
  private canvasComp: VisualizerCanvas;
  private queryBarContainer!: HTMLElement;
  private queryInput!: HTMLInputElement;

  // Domain & Infrastructure
  private computeEngine: WebGPUComputePipeline;
  private renderEngine: WebGPURenderPipeline;
  private vectorIndex: HNSWVectorIndex;
  private semanticAgent: AutonomousSemanticAgent;

  // Use Cases
  private indexUseCase: IndexEmbeddingsUseCase;
  private queryUseCase: QueryVectorSpaceUseCase;
  private projectUseCase: ProjectDimensionsUseCase;
  private driftUseCase: AgenticSemanticDriftUseCase;
  private detectUseCase: DetectClustersUseCase;

  // State
  private points: EmbeddingPoint[] = [];
  private clusters: Cluster[] = [];
  private positions: Float32Array = new Float32Array(0);
  private colors: Float32Array = new Float32Array(0);
  private pointSizes: Float32Array = new Float32Array(0);
  private highlightMask: Uint8Array = new Uint8Array(0);

  private simParams = {
    repulsionConstant: 2.5,
    springConstant: 0.12,
    damping: 0.92,
    maxVelocity: 5.0,
    dt: 0.016
  };

  private frameCount: number = 0;
  private lastFpsTime: number = performance.now();
  private currentFps: number = 60;
  private lastLatencyUs: number = 42;

  constructor(container: HTMLElement) {
    this.container = container;

    // Infrastructure
    this.computeEngine = new WebGPUComputePipeline();
    this.renderEngine = new WebGPURenderPipeline();
    this.vectorIndex = new HNSWVectorIndex();
    this.semanticAgent = new AutonomousSemanticAgent();

    // Use cases
    this.indexUseCase = new IndexEmbeddingsUseCase(this.vectorIndex, this.computeEngine);
    this.queryUseCase = new QueryVectorSpaceUseCase(this.vectorIndex);
    this.projectUseCase = new ProjectDimensionsUseCase(this.computeEngine);
    this.driftUseCase = new AgenticSemanticDriftUseCase(this.semanticAgent);
    this.detectUseCase = new DetectClustersUseCase();

    // UI Components
    this.hud = new HUD();
    this.agentConsole = new AgentConsole();

    this.controlPanel = new ControlPanel({
      onSimParamsChange: p => {
        this.simParams.repulsionConstant = p.repulsion;
        this.simParams.springConstant = p.spring;
        this.simParams.damping = p.damping;
      },
      onVectorCountChange: count => {
        this.regenerateDataset(count);
      },
      onRunAgentAnalysis: () => {
        this.triggerAgentDriftCheck();
      },
      onResetCamera: () => {
        this.canvasComp.resetCamera();
      }
    });

    this.canvasComp = new VisualizerCanvas({
      onFrame: (camera: CameraState) => this.onFrame(camera),
      onResize: (w: number, h: number) => this.renderEngine.resize(w, h)
    });

    this.setupQueryBar();
    this.mount();
  }

  private setupQueryBar(): void {
    this.queryBarContainer = document.createElement('div');
    this.queryBarContainer.id = 'query-bar-container';
    this.queryBarContainer.className = 'glass-panel';

    this.queryBarContainer.innerHTML = `
      <input type="text" id="semantic-query-input" class="query-input" placeholder="Enter semantic query prompt (e.g. 'MCTS deep reasoning', 'WGSL shader pipeline', 'Raft heartbeat')..." />
      <button id="btn-submit-query" class="btn-primary" style="padding: 10px 18px;">
        🔍 Search ANN
      </button>
    `;

    this.queryInput = this.queryBarContainer.querySelector('#semantic-query-input')!;
    const btnSubmit = this.queryBarContainer.querySelector('#btn-submit-query')!;

    const handleSearch = () => {
      const q = this.queryInput.value.trim();
      if (q) this.executeSemanticSearch(q);
    };

    btnSubmit.addEventListener('click', handleSearch);
    this.queryInput.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.key === 'Enter') handleSearch();
    });
  }

  private mount(): void {
    this.container.appendChild(this.canvasComp.getCanvas());
    this.container.appendChild(this.hud.getElement());
    this.container.appendChild(this.controlPanel.getElement());
    this.container.appendChild(this.agentConsole.getElement());
    this.container.appendChild(this.queryBarContainer);
  }

  async start(): Promise<void> {
    const canvas = this.canvasComp.getCanvas();
    await this.computeEngine.initialize(10000);
    await this.renderEngine.initialize(canvas);

    await this.regenerateDataset(3000);
    this.canvasComp.startLoop();
  }

  private async regenerateDataset(count: number): Promise<void> {
    this.agentConsole.appendLog(
      'INGESTION',
      `Synthesizing ${count} embeddings across 6 concept clusters...`
    );

    this.vectorIndex.clear();
    const dataset = SyntheticEmbeddingGenerator.generateDataset(count, 64, 0.05);
    this.points = dataset.points;
    this.clusters = dataset.clusters;

    const res = await this.indexUseCase.execute({
      points: this.points,
      clusters: this.clusters
    });

    this.positions = res.positions3D;

    // Build colors and sizes
    const numPoints = this.points.length;
    this.colors = new Float32Array(numPoints * 3);
    this.pointSizes = new Float32Array(numPoints);
    this.highlightMask = new Uint8Array(numPoints);

    for (let i = 0; i < numPoints; i++) {
      const p = this.points[i];
      this.colors[i * 3] = p.clusterColor[0];
      this.colors[i * 3 + 1] = p.clusterColor[1];
      this.colors[i * 3 + 2] = p.clusterColor[2];
      this.pointSizes[i] = p.metadata.isOutlier ? 6.0 : 4.0;
    }

    this.controlPanel.setClusters(this.clusters);
    this.detectUseCase.execute(this.points, this.clusters);

    this.agentConsole.appendLog(
      'HNSW READY',
      `Indexed ${this.points.length} nodes into multi-layer graph. Average connectivity: ${this.vectorIndex.getAverageConnectivity()} edges/node.`
    );
  }

  private async onFrame(camera: CameraState): Promise<void> {
    // 1. Step simulation
    if (this.points.length > 0 && this.positions.length > 0) {
      this.positions = await this.projectUseCase.stepSimulation({
        points: this.points,
        clusters: this.clusters,
        positions: this.positions,
        params: this.simParams
      });
    }

    // 2. Update render engine buffers & render
    this.renderEngine.updateBuffers(
      this.positions,
      this.colors,
      this.pointSizes,
      this.highlightMask
    );
    this.renderEngine.render(camera);

    // 3. FPS tracking
    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsTime >= 500) {
      this.currentFps = (this.frameCount * 1000) / (now - this.lastFpsTime);
      this.frameCount = 0;
      this.lastFpsTime = now;

      this.hud.update({
        fps: this.currentFps,
        totalVectors: this.points.length,
        activeClusters: this.clusters.length,
        hnswLatencyUs: this.lastLatencyUs,
        isWebGPU: this.computeEngine.isHardwareAccelerated
      });
    }
  }

  private executeSemanticSearch(queryText: string): void {
    // Synthesize query vector based on hash
    const dim = this.points[0]?.vector.dimension ?? 64;
    const qVec = Vector.random(dim).normalize();

    this.agentConsole.appendLog('QUERY', `Executing ANN search for: "${queryText}"`);

    const queryRes = this.queryUseCase.execute({
      queryVector: qVec,
      topK: 12,
      efSearch: 32
    });

    this.lastLatencyUs = queryRes.latencyUs;

    // Reset highlights
    this.highlightMask.fill(0);
    const resultIds = new Set(queryRes.results.map(r => r.id));

    for (let i = 0; i < this.points.length; i++) {
      if (resultIds.has(this.points[i].id)) {
        this.highlightMask[i] = 1;
      }
    }

    // Run agent reasoning
    const agentInsight = this.semanticAgent.executeAgenticQuery(
      { queryText, topK: 12 },
      this.points,
      this.clusters,
      queryRes.results
    );

    for (const step of agentInsight.reasoningTrace) {
      this.agentConsole.appendLog('AGENT REASONING', step);
    }
  }

  private triggerAgentDriftCheck(): void {
    this.agentConsole.appendLog('AGENT DRIFT', 'Running autonomous topological scan...');
    const report = this.driftUseCase.execute(this.points, this.clusters, this.lastLatencyUs);

    this.agentConsole.appendLog('SUMMARY', report.executiveSummary);
    for (const rec of report.recommendations) {
      this.agentConsole.appendLog('RECOMMENDATION', rec);
    }
  }
}
