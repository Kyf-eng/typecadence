import assert from 'node:assert/strict';
import test from 'node:test';
import {
  enforceTimingConstraints,
  extractKeystrokeFeatures,
  FixedRhythmProvider,
  HeuristicRhythmProvider,
  PlanRhythmProvider,
} from '../src/rhythm.ts';
import { DEFAULT_RHYTHM_SETTINGS, normalizeRhythmSettings } from '../src/shared.ts';
import { compilePlan, compileText, PLAN } from '../src/trajectory.ts';

test('extractKeystrokeFeatures captures ANSI distances, hands, shift state, word positions and backspaces', () => {
  const plan = compileText('Hi. There\nfa', { linear: true });
  const features = extractKeystrokeFeatures(plan.steps);
  assert.equal(features.length, plan.steps.length);

  // 'H' (paragraph-start, shifted, right hand)
  assert.equal(features[0].keyCode, 'KeyH');
  assert.equal(features[0].hand, 'right');
  assert.equal(features[0].isShifted, true);
  assert.equal(features[0].wordPosition, 'paragraph-start');
  assert.equal(features[0].distanceFromPrev, 0);

  // 'i' (word-middle, right hand, sameHandAsPrev=true, nonzero distance)
  assert.equal(features[1].keyCode, 'KeyI');
  assert.equal(features[1].wordPosition, 'word-middle');
  assert.equal(features[1].sameHandAsPrev, true);
  assert(features[1].distanceFromPrev > 1);

  // '.' (punctuation), ' ' (whitespace, thumb), 'T' (after-punctuation)
  assert.equal(features[2].wordPosition, 'punctuation');
  assert.equal(features[3].hand, 'thumb');
  assert.equal(features[3].wordPosition, 'whitespace');
  assert.equal(features[4].wordPosition, 'after-punctuation');

  // '\n' (punctuation), 'f' (paragraph-start, left), 'a' (sameHandAsPrev=true, left)
  assert.equal(features[9].keyCode, 'Enter');
  assert.equal(features[9].wordPosition, 'punctuation');
  assert.equal(features[10].wordPosition, 'paragraph-start');
  assert.equal(features[10].hand, 'left');
  assert.equal(features[11].sameHandAsPrev, true);

  // Check consecutiveBackspaces and isCognitivePause on PLAN
  const planFeatures = extractKeystrokeFeatures(PLAN);
  assert.equal(planFeatures[14].wordPosition, 'backspacing');
  assert.equal(planFeatures[14].consecutiveBackspaces, 1);
  assert.equal(planFeatures[14].isCognitivePause, true);
  assert.equal(planFeatures[15].consecutiveBackspaces, 2);
  assert.equal(planFeatures[16].consecutiveBackspaces, 3);
  assert.equal(planFeatures[21].consecutiveBackspaces, 0);
});

test('enforceTimingConstraints prevents Shift crosstalk and same-key overlap while preserving same-modifier rollover', () => {
  // 'T' (modifiers=8) -> 'h' (modifiers=0) -> 'e' (modifiers=0) -> 'l' -> 'l'
  const steps = compileText('Thell', { linear: true }).steps;
  const constrained = enforceTimingConstraints(steps, [
    { ikiMs: 200, dwellMs: 200 }, // 'T' (Shift=8) followed by 'h' (Shift=0, nextIki=50) -> clamped to 44
    { ikiMs: 50, dwellMs: 110 },  // 'h' (Shift=0) followed by 'e' (Shift=0, nextIki=70) -> rollover 110 preserved!
    { ikiMs: 70, dwellMs: 120 },  // 'e' (Shift=0) followed by 'l' (Shift=0, nextIki=65) -> rollover 120 preserved!
    { ikiMs: 65, dwellMs: 100 },  // 'l' followed by 'l' (same physical key, nextIki=60) -> clamped to 54
    { ikiMs: 60, dwellMs: 55 },
  ]);

  assert.equal(constrained[0].dwellMs, 44);
  assert.equal(constrained[1].dwellMs, 110);
  assert.equal(constrained[2].dwellMs, 120);
  assert.equal(constrained[3].dwellMs, 54);

  // Edge case: tiny nextIkiMs across modifier change gets bumped to >= 7 so dwellMs >= 1 with 6ms gap.
  const tightSteps = compileText('Th', { linear: true }).steps;
  const tightConstrained = enforceTimingConstraints(tightSteps, [
    { ikiMs: 100, dwellMs: 90 },
    { ikiMs: 3, dwellMs: 50 },
  ]);
  assert.equal(tightConstrained[1].ikiMs, 7);
  assert.equal(tightConstrained[0].dwellMs, 1);
});

test('FixedRhythmProvider and PlanRhythmProvider return valid strictly-positive timings', async () => {
  const fixed = new FixedRhythmProvider(155, 55);
  const steps = compileText('Hello world.', { linear: true }).steps;
  const timings = await fixed.predictTimings(steps);
  assert.equal(timings.length, steps.length);
  for (const timing of timings) {
    assert.equal(timing.ikiMs, 155);
    assert.equal(timing.dwellMs, 55);
  }

  const planProvider = new PlanRhythmProvider();
  const planTimings = await planProvider.predictTimings(PLAN);
  assert.equal(planTimings.length, PLAN.length);
  assert(planTimings[14].ikiMs > 1000);
  assert(planTimings.every((t) => t.ikiMs >= 1 && t.dwellMs >= 1));
});

test('HeuristicRhythmProvider models punctuation pauses, backspace acceleration, cognitive slots and rollover', async () => {
  const provider = new HeuristicRhythmProvider({ seed: 123 });
  const text = 'the quick brown fox jumps over the lazy dog. Next sentence starts here.';
  const steps = compileText(text, { linear: true }).steps;
  const timingsA = await provider.predictTimings(steps, { seed: 123 });
  const timingsB = await provider.predictTimings(steps, { seed: 123 });
  assert.deepEqual(timingsA, timingsB);
  assert(timingsA.every((t) => t.ikiMs >= 1 && t.dwellMs >= 1));

  // Rollover occurs naturally on cross-hand lowercase bursts (dwellMs > nextIkiMs)
  let rolloverCount = 0;
  for (let i = 0; i < steps.length - 1; i++) {
    if (timingsA[i].dwellMs > timingsA[i + 1].ikiMs) rolloverCount++;
  }
  assert(rolloverCount >= 5, `Expected natural rollover occurrences, got ${rolloverCount}`);

  // After-punctuation pause ('N' after '. ') exceeds word-middle average
  const features = extractKeystrokeFeatures(steps);
  const afterPunctIdx = features.findIndex((f) => f.wordPosition === 'after-punctuation');
  const middleIkis = features
    .filter((f) => f.wordPosition === 'word-middle')
    .map((f) => timingsA[f.index].ikiMs);
  const avgMiddle = middleIkis.reduce((a, b) => a + b, 0) / middleIkis.length;
  assert(timingsA[afterPunctIdx].ikiMs > avgMiddle * 1.5);

  // Backspace acceleration and cognitive pause on PLAN
  const planTimings = await provider.predictTimings(PLAN, { seed: 42 });
  assert(planTimings[14].ikiMs >= 500, 'Expected cognitive pause at PLAN[14]');
  assert(planTimings[15].ikiMs > planTimings[18].ikiMs || planTimings[14].ikiMs > planTimings[17].ikiMs,
    'Expected backspace acceleration across repeated backspaces');

  // Verify no Shift crosstalk across all predicted timings
  const constrained = enforceTimingConstraints(steps, timingsA);
  assert.deepEqual(timingsA, constrained);
});

test('normalizeRhythmSettings sanitizes engine, taskMode, revisionLevel, and clamped WPM bounds', () => {
  assert.deepEqual(normalizeRhythmSettings(), DEFAULT_RHYTHM_SETTINGS);
  assert.deepEqual(normalizeRhythmSettings({ engine: 'heuristic', targetWpm: 20, taskMode: 'copy', revisionLevel: 'high' }), {
    engine: 'heuristic',
    targetWpm: 40,
    taskMode: 'copy',
    revisionLevel: 'high',
  });
  assert.deepEqual(normalizeRhythmSettings({ targetWpm: 199.6, revisionLevel: 'none' }), {
    engine: 'onnx',
    targetWpm: 120,
    taskMode: 'compose',
    revisionLevel: 'none',
  });
  assert.deepEqual(
    normalizeRhythmSettings({ engine: 'unknown', targetWpm: Number.NaN, taskMode: 'other', revisionLevel: 'extreme' }),
    DEFAULT_RHYTHM_SETTINGS,
  );
});
