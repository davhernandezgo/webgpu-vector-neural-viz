import { Vector } from './Vector';

export interface EmbeddingPointProps {
  id: string;
  label: string;
  vector: Vector;
  projectedPosition?: [number, number, number];
  clusterId?: string;
  clusterColor?: [number, number, number];
  metadata?: Record<string, unknown>;
}

export class EmbeddingPoint {
  readonly id: string;
  readonly label: string;
  readonly vector: Vector;
  projectedPosition: [number, number, number];
  clusterId: string;
  clusterColor: [number, number, number];
  readonly metadata: Readonly<Record<string, unknown>>;

  constructor(props: EmbeddingPointProps) {
    this.id = props.id;
    this.label = props.label;
    this.vector = props.vector;
    this.projectedPosition = props.projectedPosition ?? [0, 0, 0];
    this.clusterId = props.clusterId ?? 'unassigned';
    this.clusterColor = props.clusterColor ?? [0.5, 0.5, 0.5];
    this.metadata = Object.freeze(props.metadata ? { ...props.metadata } : {});
  }

  setProjectedPosition(x: number, y: number, z: number): void {
    this.projectedPosition = [x, y, z];
  }

  setCluster(clusterId: string, color: [number, number, number]): void {
    this.clusterId = clusterId;
    this.clusterColor = color;
  }
}
