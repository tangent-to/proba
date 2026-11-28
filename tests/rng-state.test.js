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

  it('refuses a state it did not write', () => {
    const r = createRng(3);
    expect(() => r.setState({ kind: 'xoshiro128**', s: [0, 0, 0, 0], spare: null })).toThrow(/expected a state from getState/);
    expect(() => r.setState({ s: [1, 2, 3] })).toThrow(/expected a state/);
    expect(() => r.setState(null)).toThrow(/expected a state/);
  });
});
