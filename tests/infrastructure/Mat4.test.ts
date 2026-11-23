import { describe, it, expect } from 'vitest';
import { Mat4 } from '../../src/infrastructure/math/Mat4';
import { Vec3 } from '../../src/infrastructure/math/Vec3';

describe('Mat4 & Vec3 Math Primitives', () => {
  it('should initialize identity matrix', () => {
    const m = new Mat4();
    expect(m.elements[0]).toBe(1);
    expect(m.elements[5]).toBe(1);
    expect(m.elements[10]).toBe(1);
    expect(m.elements[15]).toBe(1);
    expect(m.elements[1]).toBe(0);
  });

  it('should construct valid perspective projection matrix', () => {
    const m = Mat4.create().perspective((60 * Math.PI) / 180, 16 / 9, 0.1, 1000);
    expect(m.elements[0]).toBeGreaterThan(0);
    expect(m.elements[5]).toBeGreaterThan(0);
    expect(m.elements[11]).toBe(-1);
  });

  it('should construct lookAt view matrix', () => {
    const eye = Vec3.create(0, 0, 50);
    const target = Vec3.create(0, 0, 0);
    const up = Vec3.create(0, 1, 0);

    const m = Mat4.create().lookAt(eye, target, up);
    expect(m.elements[15]).toBe(1);
    expect(m.elements[14]).toBeCloseTo(-50, 4);
  });

  it('should perform vector operations (add, cross, normalize)', () => {
    const v1 = Vec3.create(1, 0, 0);
    const v2 = Vec3.create(0, 1, 0);
    const vCross = Vec3.create().copy(v1).cross(v2);

    expect(vCross.x).toBe(0);
    expect(vCross.y).toBe(0);
    expect(vCross.z).toBe(1);
    expect(vCross.length()).toBe(1);
  });
});
