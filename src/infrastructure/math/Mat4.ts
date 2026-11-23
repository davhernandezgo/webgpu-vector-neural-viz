import { Vec3 } from './Vec3';

/**
 * 4x4 Column-Major Matrix for 3D Camera Projection & Transformations.
 * Format compatible directly with WebGPU standard uniform buffers.
 */
export class Mat4 {
  readonly elements: Float32Array;

  constructor() {
    this.elements = new Float32Array(16);
    this.identity();
  }

  static create(): Mat4 {
    return new Mat4();
  }

  identity(): this {
    const e = this.elements;
    e[0] = 1; e[1] = 0; e[2] = 0; e[3] = 0;
    e[4] = 0; e[5] = 1; e[6] = 0; e[7] = 0;
    e[8] = 0; e[9] = 0; e[10] = 1; e[11] = 0;
    e[12] = 0; e[13] = 0; e[14] = 0; e[15] = 1;
    return this;
  }

  perspective(fovRadians: number, aspect: number, near: number, far: number): this {
    const f = 1.0 / Math.tan(fovRadians / 2);
    const rangeInv = 1.0 / (near - far);
    const e = this.elements;

    e[0] = f / aspect;
    e[1] = 0;
    e[2] = 0;
    e[3] = 0;

    e[4] = 0;
    e[5] = f;
    e[6] = 0;
    e[7] = 0;

    e[8] = 0;
    e[9] = 0;
    // WebGPU standard depth mapping is [0, 1] (unlike OpenGL's [-1, 1])
    e[10] = far * rangeInv;
    e[11] = -1;

    e[12] = 0;
    e[13] = 0;
    e[14] = near * far * rangeInv;
    e[15] = 0;

    return this;
  }

  lookAt(eye: Vec3, target: Vec3, up: Vec3): this {
    const zAxis = Vec3.create(eye.x - target.x, eye.y - target.y, eye.z - target.z).normalize();
    const xAxis = Vec3.create().copy(up).cross(zAxis).normalize();
    const yAxis = Vec3.create().copy(zAxis).cross(xAxis).normalize();

    const e = this.elements;
    e[0] = xAxis.x;
    e[1] = yAxis.x;
    e[2] = zAxis.x;
    e[3] = 0;

    e[4] = xAxis.y;
    e[5] = yAxis.y;
    e[6] = zAxis.y;
    e[7] = 0;

    e[8] = xAxis.z;
    e[9] = yAxis.z;
    e[10] = zAxis.z;
    e[11] = 0;

    e[12] = -xAxis.dot(eye);
    e[13] = -yAxis.dot(eye);
    e[14] = -zAxis.dot(eye);
    e[15] = 1;

    return this;
  }

  multiply(b: Mat4): this {
    const a = this.elements;
    const be = b.elements;
    const out = new Float32Array(16);

    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        out[c * 4 + r] =
          a[r] * be[c * 4] +
          a[r + 4] * be[c * 4 + 1] +
          a[r + 8] * be[c * 4 + 2] +
          a[r + 12] * be[c * 4 + 3];
      }
    }

    this.elements.set(out);
    return this;
  }
}
