import { Vector } from '../../domain/models/Vector';
import { IVectorIndex } from '../../domain/ports/IVectorIndex';
import { HNSWSearchResult } from '../../domain/models/HNSWTypes';
import { VectorInvariants } from '../../domain/invariants/VectorInvariants';

export interface QueryVectorSpaceRequest {
  queryVector: Vector;
  topK: number;
  efSearch?: number;
  minSimilarity?: number;
  predicate?: (id: string) => boolean;
}

export interface QueryVectorSpaceResponse {
  results: HNSWSearchResult[];
  latencyUs: number;
}

export class QueryVectorSpaceUseCase {
  constructor(private readonly vectorIndex: IVectorIndex) {}

  execute(request: QueryVectorSpaceRequest): QueryVectorSpaceResponse {
    const topK = request.topK ?? 10;
    const efSearch = request.efSearch ?? Math.max(topK, 32);

    VectorInvariants.assertValidSearchParameters(topK, efSearch);
    VectorInvariants.assertFiniteNumbers(request.queryVector);

    const startTime = performance.now();
    const rawResults = request.predicate
      ? this.vectorIndex.searchFiltered(request.queryVector, topK, request.predicate, efSearch)
      : this.vectorIndex.search(request.queryVector, topK, efSearch);
    const latencyUs = Math.round((performance.now() - startTime) * 1000);

    let results = rawResults;
    if (request.minSimilarity !== undefined) {
      const minSim = request.minSimilarity;
      results = results.filter(r => r.similarity >= minSim);
    }

    return {
      results,
      latencyUs
    };
  }
}
