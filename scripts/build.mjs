import { copyFile, mkdir, rm } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = fileURLToPath(new URL('../', import.meta.url));
const output = new URL('../dist/', import.meta.url);
await rm(output, { recursive: true, force: true });
await Promise.all([
  mkdir(output, { recursive: true }),
  mkdir(new URL('icons/', output), { recursive: true }),
  mkdir(new URL('models/', output), { recursive: true }),
  mkdir(new URL('ort/', output), { recursive: true }),
]);

await Promise.all([
  build({
    absWorkingDir: root,
    entryPoints: ['src/background.ts', 'src/page.ts', 'src/sidepanel.ts', 'src/offscreen.ts'],
    outdir: 'dist',
    bundle: true,
    format: 'iife',
    platform: 'browser',
    target: 'chrome118',
    charset: 'utf8',
    legalComments: 'none',
    logLevel: 'info',
  }),
  build({
    absWorkingDir: root,
    entryPoints: ['src/rhythm-worker.ts'],
    outdir: 'dist',
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'chrome118',
    charset: 'utf8',
    legalComments: 'none',
    logLevel: 'info',
  }),
]);

await Promise.all([
  ['../manifest.json', 'manifest.json'],
  ['../assets/icons/icon-16.png', 'icons/icon-16.png'],
  ['../assets/icons/icon-32.png', 'icons/icon-32.png'],
  ['../assets/icons/icon-48.png', 'icons/icon-48.png'],
  ['../assets/icons/icon-128.png', 'icons/icon-128.png'],
  ['../src/sidepanel.html', 'sidepanel.html'],
  ['../src/sidepanel.css', 'sidepanel.css'],
  ['../src/offscreen.html', 'offscreen.html'],
  ['../models/rhythm-1m.onnx', 'models/rhythm-1m.onnx'],
  ['../models/model_spec.json', 'models/model_spec.json'],
  [
    '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
    'ort/ort-wasm-simd-threaded.wasm',
  ],
  [
    '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs',
    'ort/ort-wasm-simd-threaded.mjs',
  ],
].map(([source, destination]) => copyFile(new URL(source, import.meta.url), new URL(destination, output))));
