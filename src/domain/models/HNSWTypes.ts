import { DistanceMetric } from './DistanceMetric';
import { Vector } from './Vector';

export interface HNSWIndexConfig {
  /** Maximum number of outgoing edges per node in layers > 0 */
  m: number;
  /** Maximum number of outgoing edges per node in bottom layer 0 (typically 2 * m) */
  m0: number;
  /** Size of the dynamic candidate list during graph construction */
  efConstruction: number;
  /** Size of the dynamic candidate list during nearest neighbor search */
  efSearch: number;
  /** Distance metric used for nearest neighbor heuristics */
  metric: DistanceMetric;
  /** Normalization factor for level generation: 1 / ln(m) */
  mL: number;
  /** Whether to use diversity-preserving heuristic neighbor selection (HNSW Algorithm 4) */
  useHeuristicSelection?: boolean;
  /** Optional deterministic PRNG seed for reproducible skip-graph level assignment */
  seed?: number;
}

export interface HNSWNode {
  id: string;
  vector: Vector;
  level: number;
  /** Mapping from layer level to array of neighbor node IDs */
  neighbors: Map<number, string[]>;
}

export interface HNSWSearchResult {
  id: string;
  distance: number;
  similarity: number;
  vector: Vector;
}
