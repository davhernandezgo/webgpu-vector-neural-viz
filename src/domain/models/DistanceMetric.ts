import { Vector } from './Vector';

export enum DistanceMetric {
  COSINE = 'COSINE',
  EUCLIDEAN = 'EUCLIDEAN',
  DOT_PRODUCT = 'DOT_PRODUCT'
}

export function computeDistance(a: Vector, b: Vector, metric: DistanceMetric): number {
  switch (metric) {
    case DistanceMetric.COSINE:
      // Cosine distance = 1 - cosine similarity (in [0, 2])
      return 1 - a.cosineSimilarity(b);
    case DistanceMetric.EUCLIDEAN:
      return a.euclideanDistance(b);
    case DistanceMetric.DOT_PRODUCT:
      return -a.dot(b); // Negative dot product for distance ordering
    default:
      throw new Error(`Unsupported distance metric: ${metric}`);
  }
}

export function computeSimilarity(a: Vector, b: Vector, metric: DistanceMetric): number {
  switch (metric) {
    case DistanceMetric.COSINE:
      return a.cosineSimilarity(b);
    case DistanceMetric.EUCLIDEAN:
      return 1 / (1 + a.euclideanDistance(b));
    case DistanceMetric.DOT_PRODUCT:
      return a.dot(b);
    default:
      throw new Error(`Unsupported distance metric: ${metric}`);
  }
}
