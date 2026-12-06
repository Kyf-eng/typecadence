import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { extname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = fileURLToPath(new URL('../', import.meta.url));
const distDir = resolve(rootDir, 'dist');
const releaseDir = resolve(rootDir, 'release');

const REQUIRED_FILES = [
  'manifest.json',
  'icons/icon-16.png',
  'icons/icon-32.png',
  'icons/icon-48.png',
  'icons/icon-128.png',
  'background.js',
  'page.js',
  'sidepanel.js',
  'sidepanel.html',
  'sidepanel.css',
  'offscreen.js',
  'offscreen.html',
  'rhythm-worker.js',
  'models/rhythm-1m.onnx',
  'models/model_spec.json',
  'ort/ort-wasm-simd-threaded.wasm',
  'ort/ort-wasm-simd-threaded.mjs',
];

async function walkFiles(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...await walkFiles(full));
    } else if (entry.isFile()) {
      files.push(full);
    }
  }
  return files;
}

function assertNoRemoteRefs(relPath, content) {
  const ext = extname(relPath).toLowerCase();
  if (ext === '.html' || ext === '.css') {
    const forbidden = [
      /<script\b[^>]*\bsrc\s*=\s*["']https?:/i,
      /<link\b[^>]*\bhref\s*=\s*["']https?:/i,
      /@import\s+url\(\s*["']?https?:/i,
      /https?:\/\/(?:fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.jsdelivr\.net|unpkg\.com)/i,
    ];
    for (const pattern of forbidden) {
      if (pattern.test(content)) {
        throw new Error(`Remote resource reference found in ${relPath}: ${pattern}`);
      }
    }
  } else if (ext === '.js' || ext === '.mjs') {
    const forbidden = [
      /\bfetch\s*\(\s*["'`]https?:/i,
      /\bimport\s*\(\s*["'`]https?:/i,
      /\bimportScripts\s*\(\s*["'`]https?:/i,
      /https?:\/\/(?:fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.jsdelivr\.net|unpkg\.com)/i,
    ];
    for (const pattern of forbidden) {
      if (pattern.test(content)) {
        throw new Error(`Remote script/network reference found in ${relPath}: ${pattern}`);
      }
    }
  }
}

const pkg = JSON.parse(await readFile(resolve(rootDir, 'package.json'), 'utf8'));
const manifest = JSON.parse(await readFile(resolve(distDir, 'manifest.json'), 'utf8'));

if (manifest.version !== pkg.version) {
  throw new Error(`Version mismatch: package.json=${pkg.version} vs dist/manifest.json=${manifest.version}`);
}
const csp = manifest.content_security_policy?.extension_pages ?? '';
if (/https?:/i.test(csp)) {
  throw new Error(`Unexpected remote origin in extension_pages CSP: ${csp}`);
}

for (const reqFile of REQUIRED_FILES) {
  const target = resolve(distDir, reqFile);
  const info = await stat(target).catch(() => null);
  if (!info || !info.isFile() || info.size === 0) {
    throw new Error(`Missing or empty required dist artifact: ${reqFile}`);
  }
}

const allDistFiles = await walkFiles(distDir);
for (const filePath of allDistFiles) {
  const relPath = relative(distDir, filePath).replaceAll('\\', '/');
  if (relPath.endsWith('.DS_Store') || relPath.endsWith('Thumbs.db') || relPath.endsWith('.map')) {
    await rm(filePath, { force: true });
    continue;
  }
  if (/(?:^|\/)(?:data\/_raw|data\/samples|\.venv|ml\/artifacts|node_modules)(?:\/|$)/.test(relPath)) {
    throw new Error(`Forbidden path inside dist/: ${relPath}`);
  }
  const ext = extname(relPath).toLowerCase();
  if (['.html', '.css', '.js', '.mjs'].includes(ext)) {
    const content = await readFile(filePath, 'utf8');
    assertNoRemoteRefs(relPath, content);
  }
}

await mkdir(releaseDir, { recursive: true });
const zipName = `typecadence-v${pkg.version}-chrome-mv3.zip`;
const zipPath = resolve(releaseDir, zipName);
const shaPath = `${zipPath}.sha256`;
await rm(zipPath, { force: true });
await rm(shaPath, { force: true });

try {
  execFileSync('zip', ['-r', '-q', '-X', zipPath, '.'], { cwd: distDir, stdio: 'inherit' });
} catch {
  execFileSync('python3', [
    '-c',
    [
      'import os, sys, zipfile',
      'dist_dir, out_zip = sys.argv[1], sys.argv[2]',
      'with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:',
      '    for root, _, files in os.walk(dist_dir):',
      '        for name in sorted(files):',
      '            full = os.path.join(root, name)',
      '            arc = os.path.relpath(full, dist_dir)',
      '            zf.write(full, arc)',
    ].join('\n'),
    distDir,
    zipPath,
  ], { stdio: 'inherit' });
}

const zipBytes = await readFile(zipPath);
const sha256 = createHash('sha256').update(zipBytes).digest('hex');
await writeFile(shaPath, `${sha256}  ${zipName}\n`, 'utf8');

const listing = execFileSync('unzip', ['-Z1', zipPath], { encoding: 'utf8' })
  .split('\n')
  .map((line) => line.trim())
  .filter(Boolean);

if (!listing.includes('manifest.json')) {
  throw new Error('ZIP archive root does not contain manifest.json');
}
if (listing.some((entry) => entry.endsWith('.DS_Store') || entry.endsWith('.map') || entry.startsWith('dist/'))) {
  throw new Error(`Unexpected junk or nested dist/ path inside ZIP: ${listing.join(', ')}`);
}

const sizeMiB = (zipBytes.length / (1024 * 1024)).toFixed(2);
console.log(`Packaged ${rel(zipPath)} (${zipBytes.length} bytes / ${sizeMiB} MiB, ${listing.length} entries)`);
console.log(`SHA-256: ${sha256}`);

function rel(target) {
  return relative(rootDir, target).replaceAll('\\', '/');
}
