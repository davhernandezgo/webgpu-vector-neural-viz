import { describe, it, expect } from 'vitest';
import { BinaryHeap } from '../../src/infrastructure/hnsw/BinaryHeap';

describe('BinaryHeap Infrastructure', () => {
  it('maintains min-heap ordering across arbitrary insertions and pops', () => {
    const heap = new BinaryHeap<number>((a, b) => a - b);
    const values = [42, 7, 19, 3, 25, 7, 1, 99, 12];
    for (const v of values) {
      heap.push(v);
    }

    expect(heap.size).toBe(values.length);
    expect(heap.peek()).toBe(1);

    const popped: number[] = [];
    while (!heap.isEmpty()) {
      popped.push(heap.pop()!);
    }

    expect(popped).toEqual([1, 3, 7, 7, 12, 19, 25, 42, 99]);
    expect(heap.pop()).toBeUndefined();
  });

  it('maintains max-heap ordering via inverse comparator and heapify constructor', () => {
    const heap = new BinaryHeap<{ id: string; dist: number }>(
      (a, b) => b.dist - a.dist,
      [
        { id: 'a', dist: 0.2 },
        { id: 'b', dist: 0.9 },
        { id: 'c', dist: 0.5 },
        { id: 'd', dist: 0.1 }
      ]
    );

    expect(heap.peek()?.id).toBe('b');
    expect(heap.pop()?.id).toBe('b');
    expect(heap.pop()?.id).toBe('c');
    expect(heap.pop()?.id).toBe('a');
    expect(heap.pop()?.id).toBe('d');
    expect(heap.isEmpty()).toBe(true);
  });
});
