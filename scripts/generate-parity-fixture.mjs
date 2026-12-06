import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CAT_FEATURE_DIM, CONT_FEATURE_DIM, compileModelSpec, extractModelFeatures } from '../src/rhythm-features.ts';
import { compilePlan, compileText, PLAN } from '../src/trajectory.ts';

const specUrl = new URL('../models/model_spec.json', import.meta.url);
const outUrl = new URL('../tests/fixtures/feature_parity_golden.json', import.meta.url);

const rawSpec = JSON.parse(await readFile(specUrl, 'utf8'));
const spec = compileModelSpec(rawSpec);

function reshapeRows(flat, width) {
  const rows = [];
  for (let i = 0; i < flat.length; i += width) {
    rows.push(Array.from(flat.subarray(i, i + width)));
  }
  return rows;
}

function makeCase(name, steps, taskMode, targetWpm) {
  const { catIds, contFeats } = extractModelFeatures(steps, spec, { taskMode, targetWpm });
  return {
    name,
    task_mode: taskMode,
    target_wpm: targetWpm,
    steps,
    expected_cat_ids: reshapeRows(catIds, CAT_FEATURE_DIM),
    expected_cont_feats: reshapeRows(contFeats, CONT_FEATURE_DIM),
  };
}

// 1. PLAN 39 keys
const case1 = makeCase('plan_39_keys', PLAN, 'compose', 72);

// 2. [[draft:...]] macro rewrite
const draftPlan = compileText('We need [[draft:quick hack => clean architecture]] soon.', {
  draftMarkup: true,
  typoRate: 0,
  seed: 7,
});
const case2 = makeCase('draft_macro_rewrite', draftPlan.steps, 'compose', 65);

// 3. 7 consecutive backspaces (deleting across space, no cognitive pauseHint)
const sevenBsActions = [
  ...Array.from('old word', (ch, i) => ({
    kind: 'character',
    character: ch,
    ikiMs: i === 0 ? 260 : 140 + (i % 3) * 15,
    dwellMs: i % 2 === 0 ? 155 : 85,
  })),
  ...Array.from({ length: 7 }, (_, i) => ({
    kind: 'backspace',
    ikiMs: i === 0 ? 540 : i === 1 ? 230 : i === 2 ? 190 : 52,
    dwellMs: i === 0 ? 501 : 48,
  })),
  ...Array.from('new', (ch, i) => ({
    kind: 'character',
    character: ch,
    ikiMs: i === 0 ? 310 : 135,
    dwellMs: 92,
  })),
];
const sevenBsSteps = compilePlan(sevenBsActions, 'onew');
const case3 = makeCase('seven_consecutive_backspaces', sevenBsSteps, 'compose', 80);

// 4. Shift transitions
const shiftPlan = compileText('A!b@C#1$d% (Hi)', { linear: true });
const shiftSteps = shiftPlan.steps.map((s, idx) => ({
  ...s,
  ikiMs: 120 + (idx % 5) * 37,
  dwellMs: 65 + (idx % 4) * 20,
}));
const case4 = makeCase('shift_transitions', shiftSteps, 'copy', 95);

// 5. Ellipsis, quotes, clause punctuation, and newline boundaries with rollover timings
const boundaryPlan = compileText('Wait... "Really?" Well, yes - maybe.\nNext: ok!', { linear: true });
const boundarySteps = boundaryPlan.steps.map((s, idx) => ({
  ...s,
  ikiMs: idx === 0 ? 250 : 85 + (idx % 6) * 30,
  dwellMs: 90 + (idx % 5) * 28,
}));
const case5 = makeCase('ellipsis_and_quotes_boundaries', boundarySteps, 'compose', 58);

const payload = {
  spec_version: rawSpec.spec_version,
  cases: [case1, case2, case3, case4, case5],
};

await mkdir(dirname(fileURLToPath(outUrl)), { recursive: true });
await writeFile(outUrl, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
console.log(`Generated ${fileURLToPath(outUrl)} with ${payload.cases.length} cases`);
for (const c of payload.cases) {
  console.log(`  - ${c.name}: ${c.steps.length} steps, task=${c.task_mode}, wpm=${c.target_wpm}`);
}
