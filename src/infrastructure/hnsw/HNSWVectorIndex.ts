import { IVectorIndex } from '../../domain/ports/IVectorIndex';
import { Vector } from '../../domain/models/Vector';
import { HNSWIndexConfig, HNSWNode, HNSWSearchResult } from '../../domain/models/HNSWTypes';
import { DistanceMetric, computeDistance, computeSimilarity } from '../../domain/models/DistanceMetric';
import { BinaryHeap } from './BinaryHeap';

interface Candidate {
  id: string;
  dist: number;
}

function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Production-Grade Hierarchical Navigable Small World (HNSW) Graph Index.
 * Provides logarithmic Approximate Nearest Neighbor (ANN) search over high-dimensional vector spaces
 * using O(log ef) binary min/max heaps, diversity-preserving heuristic neighbor selection (Algorithm 4),
 * soft-delete tombstones, and metadata-filtered beam search.
 */
export class HNSWVectorIndex implements IVectorIndex {
  private readonly config: HNSWIndexConfig;
  private readonly nodes: Map<string, HNSWNode> = new Map();
  private readonly tombstones: Set<string> = new Set();
  private readonly rng: () => number;
  private enterNodeId: string | null = null;
  private maxLevel: number = -1;
  private expectedDimension: number | null = null;

  constructor(config?: Partial<HNSWIndexConfig>) {
    // Clamp m >= 2 so 1 / ln(m) remains finite and positive
    const m = Math.max(2, Math.floor(config?.m ?? 16));
    this.config = {
      m,
      m0: Math.max(m, Math.floor(config?.m0 ?? 2 * m)),
      efConstruction: Math.max(1, Math.floor(config?.efConstruction ?? 64)),
      efSearch: Math.max(1, Math.floor(config?.efSearch ?? 32)),
      metric: config?.metric ?? DistanceMetric.COSINE,
      mL: config?.mL ?? 1 / Math.log(m),
      useHeuristicSelection: config?.useHeuristicSelection ?? true,
      seed: config?.seed
    };
    this.rng = config?.seed !== undefined ? createMulberry32(config.seed) : () => Math.random();
  }

  size(): number {
    return this.nodes.size - this.tombstones.size;
  }

  deletedCount(): number {
    return this.tombstones.size;
  }

  isDeleted(id: string): boolean {
    return this.tombstones.has(id);
  }

  remove(id: string): boolean {
    if (!this.nodes.has(id) || this.tombstones.has(id)) {
      return false;
    }
    this.tombstones.add(id);
    return true;
  }

  /**
   * Rebuilds the HNSW skip-graph using only active (non-tombstoned) nodes,
   * reclaiming memory and eliminating deleted-node traversal overhead.
   * @returns Number of tombstoned entries purged during compaction.
   */
  compact(): number {
    const purged = this.tombstones.size;
    if (purged === 0) {
      return 0;
    }

    const activeItems: Array<{ id: string; vector: Vector }> = [];
    for (const [id, node] of this.nodes.entries()) {
      if (!this.tombstones.has(id)) {
        activeItems.push({ id, vector: node.vector });
      }
    }

    this.clear();
    this.insertBatch(activeItems);
    return purged;
  }

  clear(): void {
    this.nodes.clear();
    this.tombstones.clear();
    this.enterNodeId = null;
    this.maxLevel = -1;
    this.expectedDimension = null;
  }

  insert(id: string, vector: Vector): void {
    if (this.expectedDimension === null) {
      this.expectedDimension = vector.dimension;
    } else if (vector.dimension !== this.expectedDimension) {
      throw new Error(
        `Vector dimension mismatch on insert('${id}'): expected ${this.expectedDimension}, got ${vector.dimension}`
      );
    }

    const existing = this.nodes.get(id);
    if (existing) {
      if (this.tombstones.has(id)) {
        // Restore tombstoned slot in place with updated vector while keeping graph links intact
        existing.vector = vector;
        this.tombstones.delete(id);
      }
      return;
    }

    const nodeLevel = this.generateRandomLevel();
    const newNode: HNSWNode = {
      id,
      vector,
      level: nodeLevel,
      neighbors: new Map()
    };

    for (let l = 0; l <= nodeLevel; l++) {
      newNode.neighbors.set(l, []);
    }

    this.nodes.set(id, newNode);

    // If first node in the graph, make it the entry point
    if (this.enterNodeId === null) {
      this.enterNodeId = id;
      this.maxLevel = nodeLevel;
      return;
    }

    let currObj = this.enterNodeId;
    const enterNode = this.nodes.get(currObj)!;
    let dist = computeDistance(vector, enterNode.vector, this.config.metric);

    // 1. Greedy search from top level down to nodeLevel + 1
    for (let level = this.maxLevel; level > nodeLevel; level--) {
      let changed = true;
      while (changed) {
        changed = false;
        const neighbors = this.nodes.get(currObj)?.neighbors.get(level) ?? [];
        for (const nId of neighbors) {
          const nNode = this.nodes.get(nId);
          if (!nNode) continue;
          const d = computeDistance(vector, nNode.vector, this.config.metric);
          if (d < dist) {
            dist = d;
            currObj = nId;
            changed = true;
          }
        }
      }
    }

    // 2. Search and connect from min(maxLevel, nodeLevel) down to layer 0
    let candidates: Candidate[] = [{ id: currObj, dist }];

    for (let level = Math.min(this.maxLevel, nodeLevel); level >= 0; level--) {
      candidates = this.searchLayer(vector, candidates, this.config.efConstruction, level);
      const maxM = level === 0 ? this.config.m0 : this.config.m;
      const selectedNeighbors = this.selectNeighbors(candidates, maxM, id);

      // Establish bidirectional edges
      const newEdges = newNode.neighbors.get(level)!;
      for (const neighborId of selectedNeighbors) {
        if (neighborId === id) continue;
        const neighborNode = this.nodes.get(neighborId);
        if (!neighborNode) continue;

        if (!newEdges.includes(neighborId)) {
          newEdges.push(neighborId);
        }

        const neighborEdges = neighborNode.neighbors.get(level) ?? [];
        if (!neighborEdges.includes(id)) {
          neighborEdges.push(id);
          neighborNode.neighbors.set(level, neighborEdges);
        }

        // Prune neighbor edges if exceeding limit
        if (neighborEdges.length > maxM) {
          this.shrinkEdges(neighborNode, level, maxM);
        }
      }
    }

    if (nodeLevel > this.maxLevel) {
      this.maxLevel = nodeLevel;
      this.enterNodeId = id;
    }
  }

  insertBatch(items: Array<{ id: string; vector: Vector }>): void {
    for (let i = 0; i < items.length; i++) {
      this.insert(items[i].id, items[i].vector);
    }
  }

  search(query: Vector, topK: number, efSearch?: number): HNSWSearchResult[] {
    return this.searchFiltered(query, topK, undefined, efSearch);
  }

  /**
   * Executes Approximate Nearest Neighbor search with optional metadata predicate filtering.
   * Tombstoned and predicate-rejected nodes remain traversable in the skip-graph so recall
   * does not degrade, while only active matching candidates enter the returned top-K set.
   */
  searchFiltered(
    query: Vector,
    topK: number,
    predicate?: (id: string) => boolean,
    efSearch?: number
  ): HNSWSearchResult[] {
    if (topK <= 0 || this.size() === 0 || this.enterNodeId === null) {
      return [];
    }

    if (this.expectedDimension !== null && query.dimension !== this.expectedDimension) {
      throw new Error(
        `Query vector dimension mismatch: expected ${this.expectedDimension}, got ${query.dimension}`
      );
    }

    const baseEf = Math.max(topK, efSearch ?? this.config.efSearch);
    // Expand beam budget under tombstones/filters to prevent premature pruning before collecting topK matches
    const ef = predicate
      ? Math.min(this.nodes.size, Math.max(baseEf * 4, topK * 4 + this.tombstones.size))
      : this.tombstones.size > 0
        ? Math.min(this.nodes.size, Math.max(baseEf * 2, topK + this.tombstones.size))
        : baseEf;

    let currObj = this.enterNodeId;
    let dist = computeDistance(query, this.nodes.get(currObj)!.vector, this.config.metric);

    // 1. Zoom in greedily from top level down to level 1
    for (let level = this.maxLevel; level > 0; level--) {
      let changed = true;
      while (changed) {
        changed = false;
        const neighbors = this.nodes.get(currObj)?.neighbors.get(level) ?? [];
        for (const nId of neighbors) {
          const nNode = this.nodes.get(nId);
          if (!nNode) continue;
          const d = computeDistance(query, nNode.vector, this.config.metric);
          if (d < dist) {
            dist = d;
            currObj = nId;
            changed = true;
          }
        }
      }
    }

    // 2. Beam search at bottom level 0 with expanded ef capacity
    const candidates = this.searchLayer(query, [{ id: currObj, dist }], ef, 0);

    // Filter out tombstoned and predicate-rejected nodes after traversal
    const eligible = candidates.filter((c) => {
      if (this.tombstones.has(c.id)) return false;
      return predicate ? predicate(c.id) : true;
    });

    // Sort by distance ascending and return topK
    eligible.sort((a, b) => a.dist - b.dist);
    const topResults = eligible.slice(0, topK);

    return topResults.map((c) => {
      const node = this.nodes.get(c.id)!;
      const sim = computeSimilarity(query, node.vector, this.config.metric);
      return {
        id: c.id,
        distance: c.dist,
        similarity: sim,
        vector: node.vector
      };
    });
  }

  getAverageConnectivity(): number {
    if (this.nodes.size === 0) return 0;
    let totalEdges = 0;
    for (const node of this.nodes.values()) {
      const layer0 = node.neighbors.get(0);
      if (layer0) totalEdges += layer0.length;
    }
    return Math.round((totalEdges / this.nodes.size) * 10) / 10;
  }

  private searchLayer(
    query: Vector,
    entryPoints: Candidate[],
    ef: number,
    level: number
  ): Candidate[] {
    const visited = new Set<string>();
    // Min-heap of unexplored candidates (closest first)
    const candidates = new BinaryHeap<Candidate>((a, b) => a.dist - b.dist);
    // Max-heap of top-ef results (furthest on top for O(1) bound check & O(log ef) eviction)
    const results = new BinaryHeap<Candidate>((a, b) => b.dist - a.dist);

    for (const ep of entryPoints) {
      if (visited.has(ep.id)) continue;
      visited.add(ep.id);
      candidates.push(ep);
      results.push(ep);
      if (results.size > ef) {
        results.pop();
      }
    }

    while (!candidates.isEmpty()) {
      const curr = candidates.pop()!;
      const furthest = results.peek();

      if (furthest && curr.dist > furthest.dist && results.size >= ef) {
        break;
      }

      const neighbors = this.nodes.get(curr.id)?.neighbors.get(level) ?? [];
      for (const nId of neighbors) {
        if (visited.has(nId)) continue;
        visited.add(nId);

        const neighborNode = this.nodes.get(nId);
        if (!neighborNode) continue;

        const d = computeDistance(query, neighborNode.vector, this.config.metric);
        const currentFurthest = results.peek();

        if (results.size < ef || !currentFurthest || d < currentFurthest.dist) {
          const item: Candidate = { id: nId, dist: d };
          candidates.push(item);
          results.push(item);

          if (results.size > ef) {
            results.pop(); // Evict furthest in O(log ef)
          }
        }
      }
    }

    return results.toArray();
  }

  /**
   * Selects up to `maxM` neighbors using either HNSW Algorithm 4 (heuristic diversity selection
   * with pruned backfill) or simple closest-M selection (Algorithm 3).
   */
  private selectNeighbors(
    candidates: Candidate[],
    maxM: number,
    excludeId?: string
  ): string[] {
    const sorted = candidates
      .filter(c => c.id !== excludeId)
      .sort((a, b) => a.dist - b.dist);

    if (!this.config.useHeuristicSelection || sorted.length <= maxM) {
      return sorted.slice(0, maxM).map(c => c.id);
    }

    const selected: Candidate[] = [];
    const discarded: Candidate[] = [];

    for (const cand of sorted) {
      if (selected.length >= maxM) break;
      const candNode = this.nodes.get(cand.id);
      if (!candNode) continue;

      let closerToBaseThanAnySelected = true;
      for (const sel of selected) {
        const selNode = this.nodes.get(sel.id);
        if (!selNode) continue;
        const interDist = computeDistance(candNode.vector, selNode.vector, this.config.metric);
        if (interDist < cand.dist) {
          closerToBaseThanAnySelected = false;
          break;
        }
      }

      if (closerToBaseThanAnySelected) {
        selected.push(cand);
      } else {
        discarded.push(cand);
      }
    }

    // Keep pruned connections if needed to fill degree budget maxM and maintain graph reachability
    for (const fallback of discarded) {
      if (selected.length >= maxM) break;
      selected.push(fallback);
    }

    return selected.map(s => s.id);
  }

  private shrinkEdges(node: HNSWNode, level: number, maxM: number): void {
    const edges = node.neighbors.get(level);
    if (!edges || edges.length <= maxM) return;

    const seen = new Set<string>();
    const scored: Candidate[] = [];
    for (const edgeId of edges) {
      if (edgeId === node.id || seen.has(edgeId)) continue;
      seen.add(edgeId);
      const neighbor = this.nodes.get(edgeId);
      if (neighbor) {
        scored.push({
          id: edgeId,
          dist: computeDistance(node.vector, neighbor.vector, this.config.metric)
        });
      }
    }

    node.neighbors.set(level, this.selectNeighbors(scored, maxM, node.id));
  }

  private generateRandomLevel(): number {
    const uniform = this.rng();
    if (uniform === 0) return 0;
    return Math.floor(-Math.log(uniform) * this.config.mL);
  }
}
