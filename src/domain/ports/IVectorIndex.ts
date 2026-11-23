import { Vector } from '../models/Vector';
import { HNSWSearchResult } from '../models/HNSWTypes';

export interface IVectorIndex {
  insert(id: string, vector: Vector): void;
  insertBatch(items: Array<{ id: string; vector: Vector }>): void;
  search(query: Vector, topK: number, efSearch?: number): HNSWSearchResult[];
  size(): number;
  clear(): void;
  getAverageConnectivity(): number;
}
