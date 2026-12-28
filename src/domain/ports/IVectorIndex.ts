import { Vector } from '../models/Vector';
import { HNSWSearchResult } from '../models/HNSWTypes';

export interface IVectorIndex {
  insert(id: string, vector: Vector): void;
  insertBatch(items: Array<{ id: string; vector: Vector }>): void;
  search(query: Vector, topK: number, efSearch?: number): HNSWSearchResult[];
  searchFiltered(
    query: Vector,
    topK: number,
    predicate?: (id: string) => boolean,
    efSearch?: number
  ): HNSWSearchResult[];
  remove(id: string): boolean;
  isDeleted(id: string): boolean;
  deletedCount(): number;
  compact(): number;
  size(): number;
  clear(): void;
  getAverageConnectivity(): number;
}
