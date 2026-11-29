import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { help } from '../src/index.js';
import { lookup } from '../src/help.js';
import { version } from '../src/version.js';

const run = (cmd, args) => execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });

describe('types, llms.txt and help()', () => {
  beforeAll(() => run(process.execPath, ['scripts/docs.mjs', '--check']), 60000);

  it('src/version.js is package.json\'s version', () => {
    expect(version).toBe(JSON.parse(readFileSync('package.json', 'utf8')).version);
  });

  it('the types check a TypeScript user of the package', () => {
    run(process.execPath, ['node_modules/typescript/bin/tsc', '--noEmit', '--strict', '--module', 'nodenext',
      '--moduleResolution', 'nodenext', '--target', 'es2022', '--skipLibCheck', 'tests/types/usage.ts']);
  }, 60000);

  it('help() is the overview and a line per export, help(name) one export in full', async () => {
    const overview = await help();
    expect(overview).toContain('# @tangent.to/proba');
    expect(overview).toContain('- `normal`: ');
    expect(overview).not.toContain('## Reference');
    const entry = await help('normal');
    expect(entry.startsWith('### normal\n')).toBe(true);
    expect(entry).toContain('export const normal: ');
    expect(entry).not.toContain('### lognormal');
    expect(await help('proba.normal')).toBe(entry);
    expect(await help('NORMAL')).toBe(entry);
    expect(await help('norm')).toMatch(
      /nothing named "norm"\. Close: normal, lognormal, halfnormal, special\.normalCdf, special\.normalQuantile\./,
    );
    expect(await help('normalCdf')).toMatch(/^### special\.normalCdf\n/);
  });

  it('lookup finds a namespaced export by its last part', () => {
    const text = '# x\n\n## Reference\n\n### stats.GLM\n\nglm\n\n### ml.GLM\n\nother\n\n### stats.lm\n\nlm\n';
    expect(lookup(text, 'stats.GLM')).toBe('### stats.GLM\n\nglm');
    expect(lookup(text, 'glm')).toBe('### stats.GLM\n\nglm\n\n### ml.GLM\n\nother');
    expect(lookup(text)).toBe('# x\n');
  });
});
