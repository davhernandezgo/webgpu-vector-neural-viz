/**
 * WebGPU Device Context Manager.
 * Safely requests GPUAdapter and GPUDevice, checks hardware capabilities,
 * and manages device lifecycles.
 */
export class WebGPUDeviceContext {
  private adapter: GPUAdapter | null = null;
  private device: GPUDevice | null = null;

  static isSupported(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu !== undefined;
  }

  async initialize(): Promise<GPUDevice> {
    if (!WebGPUDeviceContext.isSupported()) {
      throw new Error('WebGPU is not supported in this runtime environment.');
    }

    this.adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance'
    });

    if (!this.adapter) {
      throw new Error('No suitable WebGPU adapter found.');
    }

    this.device = await this.adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(
          this.adapter.limits.maxStorageBufferBindingSize,
          256 * 1024 * 1024
        ),
        maxComputeWorkgroupStorageSize: 16384
      }
    });

    return this.device;
  }

  getDevice(): GPUDevice {
    if (!this.device) {
      throw new Error('WebGPU device not initialized. Call initialize() first.');
    }
    return this.device;
  }

  getAdapter(): GPUAdapter | null {
    return this.adapter;
  }

  dispose(): void {
    if (this.device) {
      this.device.destroy();
      this.device = null;
    }
    this.adapter = null;
  }
}
