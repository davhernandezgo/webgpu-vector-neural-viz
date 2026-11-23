import { IVectorIndex } from '../../domain/ports/IVectorIndex';
import { Vector } from '../../domain/models/Vector';
import { HNSWIndexConfig, HNSWNode, HNSWSearchResult } from '../../domain/models/HNSWTypes';
import { DistanceMetric, computeDistance, computeSimilarity } from '../../domain/models/DistanceMetric';

/**
 * Production-Grade Hierarchical Navigable Small World (HNSW) Graph Index.
 * Provides logarithmic Approximate Nearest Neighbor (ANN) search over high-dimensional vector spaces.
 */
export class HNSWVectorIndex implements IVectorIndex {
  private readonly config: HNSWIndexConfig;
  private readonly nodes: Map<string, HNSWNode> = new Map();
  private enterNodeId: string | null = null;
  private maxLevel: number = -1;

  constructor(config?: Partial<HNSWIndexConfig>) {
    const m = config?.m ?? 16;
    this.config = {
      m,
      m0: config?.m0 ?? 2 * m,
      efConstruction: config?.efConstruction ?? 64,
      efSearch: config?.efSearch ?? 32,
      metric: config?.metric ?? DistanceMetric.COSINE,
      mL: config?.mL ?? 1 / Math.log(m)
    };
  }

  size(): number {
    return this.nodes.size;
  }

  clear(): void {
    this.nodes.clear();
    this.enterNodeId = null;
    this.maxLevel = -1;
  }

  insert(id: string, vector: Vector): void {
    if (this.nodes.has(id)) {
      return; // Already indexed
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
    let candidates: Array<{ id: string; dist: number }> = [{ id: currObj, dist }];

    for (let level = Math.min(this.maxLevel, nodeLevel); level >= 0; level--) {
      candidates = this.searchLayer(vector, candidates, this.config.efConstruction, level);
      const maxM = level === 0 ? this.config.m0 : this.config.m;
      const selectedNeighbors = this.selectNeighbors(candidates, maxM);

      // Establish bidirectional edges
      for (const neighborId of selectedNeighbors) {
        const neighborNode = this.nodes.get(neighborId);
        if (!neighborNode) continue;

        newNode.neighbors.get(level)!.push(neighborId);
        const neighborEdges = neighborNode.neighbors.get(level) ?? [];
        neighborEdges.push(id);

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
    if (this.nodes.size === 0 || this.enterNodeId === null) {
      return [];
    }

    const ef = Math.max(topK, efSearch ?? this.config.efSearch);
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

    // 2. Beam search at bottom level 0 with efSearch capacity
    const candidates = this.searchLayer(query, [{ id: currObj, dist }], ef, 0);

    // Sort by distance ascending and return topK
    candidates.sort((a, b) => a.dist - b.dist);
    const topResults = candidates.slice(0, topK);

    return topResults.map(c => {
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
    entryPoints: Array<{ id: string; dist: number }>,
    ef: number,
    level: number
  ): Array<{ id: string; dist: number }> {
    const visited = new Set<string>();
    for (const ep of entryPoints) {
      visited.add(ep.id);
    }

    // Candidate set: pool of unexplored nodes
    const candidates = [...entryPoints];
    // Dynamic top-results set
    const results = [...entryPoints];

    while (candidates.length > 0) {
      // Extract candidate with minimal distance
      candidates.sort((a, b) => a.dist - b.dist);
      const curr = candidates.shift()!;

      // Find furthest element in current results
      results.sort((a, b) => a.dist - b.dist);
      const furthestResult = results[results.length - 1];

      if (curr.dist > furthestResult.dist && results.length >= ef) {
        break;
      }

      const neighbors = this.nodes.get(curr.id)?.neighbors.get(level) ?? [];
      for (const nId of neighbors) {
        if (!visited.has(nId)) {
          visited.add(nId);
          const neighborNode = this.nodes.get(nId);
          if (!neighborNode) continue;

          const d = computeDistance(query, neighborNode.vector, this.config.metric);
          if (results.length < ef || d < furthestResult.dist) {
            candidates.push({ id: nId, dist: d });
            results.push({ id: nId, dist: d });

            if (results.length > ef) {
              results.sort((a, b) => a.dist - b.dist);
              results.pop(); // Evict furthest
            }
          }
        }
      }
    }

    return results;
  }

  private selectNeighbors(
    candidates: Array<{ id: string; dist: number }>,
    maxM: number
  ): string[] {
    candidates.sort((a, b) => a.dist - b.dist);
    return candidates.slice(0, maxM).map(c => c.id);
  }

  private shrinkEdges(node: HNSWNode, level: number, maxM: number): void {
    const edges = node.neighbors.get(level);
    if (!edges || edges.length <= maxM) return;

    // Rank neighbors by distance to node.vector
    const scored: Array<{ id: string; dist: number }> = [];
    for (const edgeId of edges) {
      const neighbor = this.nodes.get(edgeId);
      if (neighbor) {
        scored.push({
          id: edgeId,
          dist: computeDistance(node.vector, neighbor.vector, this.config.metric)
        });
      }
    }
    scored.sort((a, b) => a.dist - b.dist);
    node.neighbors.set(level, scored.slice(0, maxM).map(s => s.id));
  }

  private generateRandomLevel(): number {
    const uniform = Math.random();
    if (uniform === 0) return 0;
    return Math.floor(-Math.log(uniform) * this.config.mL);
  }
}
