import { describe, expect, it } from 'vitest';
import { createRng } from '../src/index.js';

describe('rng state', () => {
  it('resumes exactly where it stopped, through JSON, spare normal included', () => {
    const a = createRng(42);
    for (let i = 0; i < 7; i++) a.float();
    a.normal(); // leaves a spare
    const saved = JSON.parse(JSON.stringify(a.getState()));
    expect(saved.spare).not.toBeNull();
    const ahead = [a.normal(), a.float(), a.int(), a.normal()];
    const b = createRng(1);
    b.setState(saved);
    expect([b.normal(), b.float(), b.int(), b.normal()]).toEqual(ahead);
  });

  it('writes unsigned words, after the XORs have made them signed, and reads them back', () => {
    const a = createRng(7);
    for (let i = 0; i < 1000; i++) {
      a.int();
      const st = a.getState();
      expect(st.s.every((w) => Number.isInteger(w) && w >= 0 && w <= 0xffffffff)).toBe(true);
    }
    const b = createRng(0);
    b.setState(a.getState());
    expect(Array.from({ length: 5 }, () => b.int())).toEqual(Array.from({ length: 5 }, () => a.int()));
  });

  it('refuses a state it did not write', () => {
    const r = createRng(3);
    expect(() => r.setState({ kind: 'xoshiro128**', s: [0, 0, 0, 0], spare: null })).toThrow(/expected a state from getState/);
    expect(() => r.setState({ s: [1, 2, 3] })).toThrow(/expected a state/);
    expect(() => r.setState(null)).toThrow(/expected a state/);
  });
});

describe('shuffle', () => {
  it('returns a permutation and leaves the array as it is', () => {
    const rng = createRng(42);
    const rows = Array.from({ length: 50 }, (_, i) => i);
    const copy = rows.slice();
    const shuffled = rng.shuffle(rows);
    expect(rows).toEqual(copy);
    expect(shuffled).not.toEqual(rows);
    expect(shuffled.slice().sort((a, b) => a - b)).toEqual(rows);
  });

  it('is reproducible from the seed', () => {
    expect(createRng(7).shuffle('abcdefgh')).toEqual(createRng(7).shuffle('abcdefgh'));
  });

  it('puts each element in each position about equally often', () => {
    const rng = createRng(1);
    const counts = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    const n = 40000;
    for (let k = 0; k < n; k++) rng.shuffle([0, 1, 2, 3]).forEach((v, pos) => counts[v][pos]++);
    for (const row of counts) for (const c of row) expect(Math.abs(c / n - 0.25)).toBeLessThan(0.01);
  });
});
