/**
 * Generic binary heap supporting arbitrary min/max priority ordering.
 * Comparator returns < 0 when `a` has higher priority than `b`.
 */
export class BinaryHeap<T> {
  private readonly items: T[] = [];
  private readonly compare: (a: T, b: T) => number;

  constructor(compare: (a: T, b: T) => number, initialItems?: readonly T[]) {
    this.compare = compare;
    if (initialItems && initialItems.length > 0) {
      this.items.push(...initialItems);
      for (let i = Math.floor(this.items.length / 2) - 1; i >= 0; i--) {
        this.siftDown(i);
      }
    }
  }

  get size(): number {
    return this.items.length;
  }

  isEmpty(): boolean {
    return this.items.length === 0;
  }

  peek(): T | undefined {
    return this.items[0];
  }

  push(item: T): void {
    this.items.push(item);
    this.siftUp(this.items.length - 1);
  }

  pop(): T | undefined {
    const length = this.items.length;
    if (length === 0) return undefined;
    const top = this.items[0];
    const last = this.items.pop()!;
    if (length > 1) {
      this.items[0] = last;
      this.siftDown(0);
    }
    return top;
  }

  toArray(): T[] {
    return [...this.items];
  }

  private siftUp(index: number): void {
    let idx = index;
    while (idx > 0) {
      const parentIdx = (idx - 1) >> 1;
      if (this.compare(this.items[idx], this.items[parentIdx]) < 0) {
        const tmp = this.items[idx];
        this.items[idx] = this.items[parentIdx];
        this.items[parentIdx] = tmp;
        idx = parentIdx;
      } else {
        break;
      }
    }
  }

  private siftDown(index: number): void {
    let idx = index;
    const length = this.items.length;
    while (true) {
      const left = idx * 2 + 1;
      const right = left + 1;
      let best = idx;

      if (left < length && this.compare(this.items[left], this.items[best]) < 0) {
        best = left;
      }
      if (right < length && this.compare(this.items[right], this.items[best]) < 0) {
        best = right;
      }
      if (best === idx) break;

      const tmp = this.items[idx];
      this.items[idx] = this.items[best];
      this.items[best] = tmp;
      idx = best;
    }
  }
}
