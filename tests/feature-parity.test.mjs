import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import {
  CAT_FEATURE_DIM,
  CONT_FEATURE_DIM,
  compileModelSpec,
  extractModelFeatures,
  extractStaticModelFeatures,
} from '../src/rhythm-features.ts';
import { PLAN } from '../src/trajectory.ts';

const spec = compileModelSpec(
  JSON.parse(await readFile(new URL('../models/model_spec.json', import.meta.url), 'utf8')),
);
const golden = JSON.parse(
  await readFile(new URL('./fixtures/feature_parity_golden.json', import.meta.url), 'utf8'),
);

function getRow(flat, row, width) {
  return Array.from(flat.subarray(row * width, (row + 1) * width));
}

test('model_spec.json covers 54-key vocab and 50 ANSI coordinates/hands/fingers', () => {
  assert.equal(spec.raw.key_vocab.length, 54);
  assert.equal(Object.keys(spec.raw.ansi_key_coords).length, 50);
  assert.equal(Object.keys(spec.raw.ansi_key_hand).length, 50);
  assert.equal(Object.keys(spec.raw.ansi_key_finger).length, 50);
  assert.equal(Object.keys(spec.raw.char_to_physical).length, 95);
  assert.equal(spec.raw.cat_feature_names.length, CAT_FEATURE_DIM);
  assert.equal(spec.raw.cont_feature_names.length, CONT_FEATURE_DIM);
});

test('TS feature extraction matches all 5 golden parity fixture cases', () => {
  assert.equal(golden.cases.length, 5);
  for (const tc of golden.cases) {
    const { catIds, contFeats, numSteps } = extractModelFeatures(tc.steps, spec, {
      taskMode: tc.task_mode,
      targetWpm: tc.target_wpm,
    });
    assert.equal(numSteps, tc.steps.length);
    for (let t = 0; t < numSteps; t++) {
      assert.deepEqual(getRow(catIds, t, CAT_FEATURE_DIM), tc.expected_cat_ids[t], `${tc.name} cat[${t}]`);
      const actualCont = getRow(contFeats, t, CONT_FEATURE_DIM);
      const expectedCont = tc.expected_cont_feats[t];
      for (let c = 0; c < CONT_FEATURE_DIM; c++) {
        assert.ok(
          Math.abs(actualCont[c] - expectedCont[c]) < 1e-7,
          `${tc.name} cont[${t}][${c}] diff=${Math.abs(actualCont[c] - expectedCont[c])}`,
        );
      }
    }

    // Static extractor preserves cols 0..23 & 27(ema_0) and zeros 24..26.
    const staticTensors = extractStaticModelFeatures(tc.steps, spec, {
      taskMode: tc.task_mode,
      targetWpm: tc.target_wpm,
    });
    assert.deepEqual(Array.from(staticTensors.catIds), Array.from(catIds));
    for (let t = 0; t < numSteps; t++) {
      const base = t * CONT_FEATURE_DIM;
      for (let c = 0; c < 24; c++) {
        assert.equal(staticTensors.contFeats[base + c], contFeats[base + c]);
      }
      assert.equal(staticTensors.contFeats[base + 24], 0);
      assert.equal(staticTensors.contFeats[base + 25], 0);
      assert.equal(staticTensors.contFeats[base + 26], 0);
    }
  }
});

test('Feature semantics verify PLAN 39-key, 7-backspace burst, Shift edges, and ellipsis/quote boundaries', () => {
  const byName = Object.fromEntries(golden.cases.map((c) => [c.name, c]));

  // 1. PLAN: step 3 ('r') is deleted at step 4 -> will_be_deleted[3] = 1; steps 7..13 deleted at 14..20 -> 1.
  const planCase = byName.plan_39_keys;
  assert.equal(planCase.steps.length, PLAN.length);
  assert.equal(PLAN.length, 39);
  assert.equal(planCase.expected_cont_feats[2][20], 0);
  assert.equal(planCase.expected_cont_feats[3][20], 1);
  assert.equal(planCase.expected_cont_feats[4][21], 0); // single typo BS is not phrase revision
  for (let i = 7; i <= 13; i++) {
    assert.equal(planCase.expected_cont_feats[i][20], 1, `PLAN[${i}] should have will_be_deleted=1`);
  }
  assert.equal(planCase.expected_cont_feats[14][21], 1); // first BS of 'The pla'
  assert.equal(planCase.expected_cont_feats[15][21], 0);
  assert.equal(planCase.expected_cont_feats[21][19], 1); // is_post_backspace on 'T' after BS burst

  // 2. Seven consecutive backspaces without pauseHint still marks is_phrase_revision_bs on first BS.
  const bsCase = byName.seven_consecutive_backspaces;
  assert.equal(bsCase.expected_cont_feats[8][21], 1);
  assert.equal(bsCase.expected_cont_feats[9][21], 0);
  assert.equal(bsCase.expected_cont_feats[15][19], 1); // is_post_backspace
  assert.equal(bsCase.expected_cont_feats[3][20], 1); // ' ' at index 3 deleted within 16 steps

  // 3. Ellipsis & quote boundaries: 'Wait... "Really?" Well, yes - maybe.\nNext: ok!'
  const boundCase = byName.ellipsis_and_quotes_boundaries;
  const chars = boundCase.steps.map((s) => (s.kind === 'enter' ? '\n' : s.character));
  const bdIdx = (subIdx) => boundCase.expected_cat_ids[subIdx][10];
  // Index 0 ('W') -> SEQ_OR_PARA_START (3)
  assert.equal(bdIdx(0), 3);
  // Ellipsis second '.' at index 5 and third '.' at index 6 -> NOT AFTER_SENT_PUNCT (4), must be 7
  assert.equal(chars[5], '.');
  assert.equal(bdIdx(5), 7);
  assert.equal(chars[6], '.');
  assert.equal(bdIdx(6), 7);
  // Opening '"' at index 8 after 'Wait... ' -> OTHER_PUNCT -> 7
  assert.equal(chars[8], '"');
  assert.equal(bdIdx(8), 7);
  // 'R' at index 9 after 'Wait... "' -> WORD_START (6), not AFTER_SENT_PUNCT
  assert.equal(chars[9], 'R');
  assert.equal(bdIdx(9), 6);
  // 'W' in 'Well' after 'Wait... "Really?" ' -> before ends with '?" ', not sentence punct -> WORD_START (6)
  const wellIdx = chars.indexOf('W', 10);
  assert.equal(bdIdx(wellIdx), 6);
  // 'y' in 'yes' after 'Well, ' -> AFTER_CLAUSE_PUNCT (5)
  const yesIdx = chars.indexOf('y', wellIdx);
  assert.equal(bdIdx(yesIdx), 5);
  // 'm' in 'maybe' after 'yes - ' -> AFTER_CLAUSE_PUNCT (5)
  const maybeIdx = chars.indexOf('m', yesIdx);
  assert.equal(bdIdx(maybeIdx), 5);
  // '\n' -> NEWLINE (1), 'N' in 'Next' -> SEQ_OR_PARA_START (3)
  const nlIdx = chars.indexOf('\n');
  assert.equal(bdIdx(nlIdx), 1);
  assert.equal(bdIdx(nlIdx + 1), 3);
  // 'o' in 'ok!' after 'Next: ' -> AFTER_SENT_PUNCT (4)
  const okIdx = chars.indexOf('o', nlIdx);
  assert.equal(bdIdx(okIdx), 4);
});
