import { Vector } from './Vector';

export interface ClusterProps {
  id: string;
  name: string;
  color: [number, number, number];
  tags?: string[];
  centroid?: Vector;
}

export class Cluster {
  readonly id: string;
  readonly name: string;
  readonly color: [number, number, number];
  readonly tags: string[];
  centroid: Vector | null;
  pointCount: number = 0;
  variance: number = 0;

  constructor(props: ClusterProps) {
    this.id = props.id;
    this.name = props.name;
    this.color = props.color;
    this.tags = props.tags ? [...props.tags] : [];
    this.centroid = props.centroid ?? null;
  }

  updateCentroid(points: Vector[]): void {
    if (points.length === 0) return;
    const dimension = points[0].dimension;
    const sum = new Float32Array(dimension);

    for (let p = 0; p < points.length; p++) {
      const v = points[p].values;
      for (let d = 0; d < dimension; d++) {
        sum[d] += v[d];
      }
    }

    const inv = 1 / points.length;
    for (let d = 0; d < dimension; d++) {
      sum[d] *= inv;
    }

    this.centroid = new Vector(sum);
    this.pointCount = points.length;

    // Calculate variance (average squared distance from centroid)
    let totalVar = 0;
    for (let p = 0; p < points.length; p++) {
      totalVar += points[p].euclideanDistanceSq(this.centroid);
    }
    this.variance = totalVar / points.length;
  }
}
