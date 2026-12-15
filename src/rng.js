/**
 * Create a seeded random number generator, the `rng` that `sample` and
 * `sampleN` take.
 *
 * xoshiro128** seeded through splitmix32: deterministic across platforms,
 * fast, and good enough for statistical simulation (not for cryptography).
 *
 * `getState()` returns the generator's position as plain JSON data, and
 * `setState(state)` puts a generator there, so a long computation (a training
 * run) can stop, be saved, and resume drawing exactly where it left off.
 *
 * @param {number} [seed=Date.now()] - any number, reduced to an unsigned
 *   32-bit integer (`seed >>> 0`)
 * @returns {import('./index.js').Rng} `{ float, int, normal, shuffle, seed, getState, setState }`
 * @example
 * const rng = createRng(42);
 * rng.float();                          // 0.15377165154351735
 * normal.sampleN({ mu: 0, sigma: 1 }, rng, 1000); // 1000 draws, the same on every run
 */
export function createRng(seed = Date.now()) {
  // splitmix32 to spread the seed into four non-zero 32-bit words
  let sm = seed >>> 0;
  const splitmix = () => {
    sm = (sm + 0x9e3779b9) >>> 0;
    let z = sm;
    z = Math.imul(z ^ (z >>> 16), 0x21f0aaad);
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
    return (z ^ (z >>> 15)) >>> 0;
  };
  let s0 = splitmix();
  let s1 = splitmix();
  let s2 = splitmix();
  let s3 = splitmix();
  if ((s0 | s1 | s2 | s3) === 0) s0 = 1;

  const rotl = (x, k) => ((x << k) | (x >>> (32 - k))) >>> 0;

  /** Next uint32 from xoshiro128** */
  function int() {
    const result = (Math.imul(rotl(Math.imul(s1, 5) >>> 0, 7), 9)) >>> 0;
    const t = (s1 << 9) >>> 0;
    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= t;
    s3 = rotl(s3, 11);
    return result;
  }

  /** Uniform float in [0, 1) with 53-bit resolution */
  function float() {
    const hi = int() >>> 6; // 26 bits
    const lo = int() >>> 5; // 27 bits
    return (hi * 134217728 + lo) / 9007199254740992;
  }

  // Standard normal via polar Box-Muller with a spare
  let spare = null;
  function normal() {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u, v, s;
    do {
      u = 2 * float() - 1;
      v = 2 * float() - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const mul = Math.sqrt(-2 * Math.log(s) / s);
    spare = v * mul;
    return u * mul;
  }

  /**
   * A shuffled copy of `array` (Fisher–Yates, drawing with `float`). The array
   * itself is left as it is: shuffling the rows a notebook goes on using would
   * pair them wrongly afterwards, without an error.
   */
  function shuffle(array) {
    const out = Array.from(array);
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(float() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }
  /** The position: the four state words and Box–Muller's spare, as JSON data. */
  function getState() {
    // XOR leaves the words as signed 32-bit integers; the same bits, written unsigned.
    return { kind: 'xoshiro128**', s: [s0 >>> 0, s1 >>> 0, s2 >>> 0, s3 >>> 0], spare };
  }

  /** Move to a position `getState` returned, from this or any other generator. */
  function setState(state) {
    const words = state?.s;
    if (state?.kind !== 'xoshiro128**' || !Array.isArray(words) || words.length !== 4 ||
      !words.every((w) => Number.isInteger(w) && w >= 0 && w <= 0xffffffff) ||
      (words[0] | words[1] | words[2] | words[3]) === 0 ||
      !(state.spare === null || Number.isFinite(state.spare))) {
      throw new Error('setState: expected a state from getState()');
    }
    [s0, s1, s2, s3] = words.map((w) => w >>> 0);
    spare = state.spare;
  }

  return { float, int, normal, shuffle, seed, getState, setState };
}
