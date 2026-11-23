export class AgentConsole {
  private element: HTMLElement;
  private logContainer!: HTMLElement;

  constructor() {
    this.element = document.createElement('div');
    this.element.id = 'agent-console';
    this.element.className = 'glass-panel';
    this.render();
  }

  getElement(): HTMLElement {
    return this.element;
  }

  private render(): void {
    this.element.innerHTML = `
      <div class="section-title">Autonomous Agent Telemetry</div>
      <div id="agent-logs" class="agent-logs">
        <div class="log-entry">
          <span class="log-prefix">[AGENT INITIALIZED]</span> Semantic observer online. Monitoring HNSW index topology and cluster drift.
        </div>
      </div>
    `;

    this.logContainer = this.element.querySelector('#agent-logs')!;
  }

  appendLog(prefix: string, message: string): void {
    const entry = document.createElement('div');
    entry.className = 'log-entry';
    entry.innerHTML = `<span class="log-prefix">[${prefix}]</span> ${message}`;
    this.logContainer.appendChild(entry);
    this.logContainer.scrollTop = this.logContainer.scrollHeight;
  }

  clear(): void {
    this.logContainer.innerHTML = '';
  }
}
