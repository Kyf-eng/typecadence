import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { enforceTimingConstraints } from '../src/rhythm.ts';
import { compileModelSpec } from '../src/rhythm-features.ts';
import { createMulberry32, DEFAULT_EMA_ANCHOR_BETA, OnnxRhythmCore, sampleMdnStep } from '../src/rhythm-onnx-core.ts';
import { NodeOnnxRhythmProvider } from '../src/rhythm-onnx-node.ts';
import { OffscreenOnnxRhythmProvider } from '../src/rhythm-offscreen.ts';
import { HeuristicRhythmProvider } from '../src/rhythm.ts';
import { compileText, PLAN, verifyFinalConservation } from '../src/trajectory.ts';

const spec = compileModelSpec(
  JSON.parse(await readFile(new URL('../models/model_spec.json', import.meta.url), 'utf8')),
);
const smokeOnnxPath = fileURLToPath(new URL('../ml/artifacts/smoke/rhythm-1m-smoke.onnx', import.meta.url));
const productionOnnxPath = fileURLToPath(new URL('../models/rhythm-1m.onnx', import.meta.url));

test('OnnxRhythmCore executes KV-cache ping-pong, attnMask sliding, dynamic feedback, and guardrails', async () => {
  const observedMasks = [];
  const observedDynamic = [];
  const pastKRefs = [];
  const returnedBuffers = [];

  // Fixed MDN predicting ~135ms IKI and ~140ms dwell (triggers rollover when consecutive)
  const fixedMdn = new Float32Array(48);
  for (let k = 0; k < 8; k++) {
    fixedMdn[k * 6 + 0] = -Math.log(8);
    fixedMdn[k * 6 + 1] = Math.log(135);
    fixedMdn[k * 6 + 2] = Math.log(140);
    fixedMdn[k * 6 + 3] = 0.08;
    fixedMdn[k * 6 + 4] = 0.06;
    fixedMdn[k * 6 + 5] = 0.1;
  }

  let stepCounter = 0;
  const mockRunner = {
    async runStep(input) {
      observedMasks.push(Array.from(input.attnMask));
      observedDynamic.push([
        input.contFeats[24],
        input.contFeats[25],
        input.contFeats[26],
        input.contFeats[27],
      ]);
      pastKRefs.push(input.pastK);

      const nextK = new Float32Array(input.pastK.length);
      const nextV = new Float32Array(input.pastV.length);
      nextK[0] = stepCounter + 1;
      nextV[0] = stepCounter + 101;
      returnedBuffers.push(nextK);
      stepCounter++;
      return { mdnParams: fixedMdn, presentK: nextK, presentV: nextV };
    },
  };

  const core = new OnnxRhythmCore(mockRunner, spec);
  const steps = compileText('Abcd', { linear: true }).steps; // 'A' (shifted) -> 'b' (unshifted) -> 'c' -> 'd'
  const timings = await core.predictTimings(steps, { seed: 77, targetWpm: 80, taskMode: 'compose' });

  assert.equal(timings.length, 4);
  // Mask grows backward from index 127 while index 128 is always 0.0.
  assert.equal(observedMasks[0][128], 0.0);
  assert.equal(observedMasks[0][127], -1e4);
  assert.equal(observedMasks[1][127], 0.0);
  assert.equal(observedMasks[1][126], -1e4);
  assert.equal(observedMasks[2][126], 0.0);

  // KV-cache ping-pong: step t+1 receives presentK produced at step t.
  assert.strictEqual(pastKRefs[1], returnedBuffers[0]);
  assert.strictEqual(pastKRefs[2], returnedBuffers[1]);

  // Step 0 has zeroed prev_log_iki/dwell/rollover and initial ema_0.
  assert.equal(observedDynamic[0][0], 0);
  assert.equal(observedDynamic[0][1], 0);
  assert.equal(observedDynamic[0][2], 0);
  const expectedEma0 = Math.fround(Math.log(12000 / 80) - 5.0);
  assert.ok(Math.abs(observedDynamic[0][3] - expectedEma0) < 1e-6);

  // Step 1 has non-zero prev_log_iki/dwell and prev_rollover == 0; Step 2 reflects rollover if dwell_0 > iki_1.
  assert.notEqual(observedDynamic[1][0], 0);
  assert.notEqual(observedDynamic[1][1], 0);
  assert.equal(observedDynamic[1][2], 0);

  // enforceTimingConstraints ensures 'A' (shifted) -> 'b' (unshifted) maintains >= 6ms gap.
  assert.ok(timings[0].dwellMs <= timings[1].ikiMs - 6);
  assert.deepEqual(timings, enforceTimingConstraints(steps, timings));
});

test('Mulberry32 and sampleMdnStep produce deterministic guarded samples', () => {
  const rngA = createMulberry32(99);
  const rngB = createMulberry32(99);
  const drawsA = Array.from({ length: 5 }, () => rngA());
  const drawsB = Array.from({ length: 5 }, () => rngB());
  assert.deepEqual(drawsA, drawsB);
  assert.deepEqual(drawsA, [
    0.2604658124037087,
    0.8048227655235678,
    0.5408715349622071,
    0.6902434257790446,
    0.001138708321377635,
  ]);

  const mdn = new Float32Array(48);
  for (let k = 0; k < 8; k++) {
    mdn[k * 6 + 0] = -Math.log(8);
    mdn[k * 6 + 1] = Math.log(150);
    mdn[k * 6 + 2] = Math.log(90);
    mdn[k * 6 + 3] = 0.25;
    mdn[k * 6 + 4] = 0.15;
    mdn[k * 6 + 5] = 0.2;
  }
  const s1 = sampleMdnStep(
    mdn,
    { boundaryId: 7, isPhraseRevisionBs: 0, consecBs: 0, targetWpm: 72, taskMode: 'compose' },
    createMulberry32(99),
    spec,
  );
  const s2 = sampleMdnStep(
    mdn,
    { boundaryId: 7, isPhraseRevisionBs: 0, consecBs: 0, targetWpm: 72, taskMode: 'compose' },
    createMulberry32(99),
    spec,
  );
  assert.deepEqual(s1, s2);
  assert.ok(Math.abs(s1.ikiMs - 130.99935905657168) < 1e-12);
  assert.ok(Math.abs(s1.dwellMs - 98.6048750200032) < 1e-12);
  assert.ok(s1.ikiMs >= 20 && s1.ikiMs <= 1200);
  assert.ok(s1.dwellMs >= 25 && s1.dwellMs <= 350);
});

test('NodeOnnxRhythmProvider loads smoke ONNX, generates deterministic conserved timings across modes', async (t) => {
  if (!existsSync(smokeOnnxPath)) {
    t.skip(`Smoke ONNX not found at ${smokeOnnxPath}`);
    return;
  }

  const provider = await NodeOnnxRhythmProvider.create({ modelPath: smokeOnnxPath });
  try {
    // 1. PLAN 39-key regression plan
    const planTimingsA = await provider.predictTimings(PLAN, {
      seed: 2026,
      targetWpm: 72,
      taskMode: 'compose',
    });
    const planTimingsB = await provider.predictTimings(PLAN, {
      seed: 2026,
      targetWpm: 72,
      taskMode: 'compose',
    });
    const planTimingsDiff = await provider.predictTimings(PLAN, {
      seed: 2027,
      targetWpm: 72,
      taskMode: 'compose',
    });

    assert.equal(planTimingsA.length, PLAN.length);
    assert.deepEqual(planTimingsA, planTimingsB);
    assert.notDeepEqual(planTimingsA, planTimingsDiff);
    assert.deepEqual(planTimingsA, enforceTimingConstraints(PLAN, planTimingsA));
    for (const item of planTimingsA) {
      assert.ok(Number.isInteger(item.ikiMs) && item.ikiMs >= 1);
      assert.ok(Number.isInteger(item.dwellMs) && item.dwellMs >= 1);
    }

    // 2. Compiled trajectory with typos + [[draft:...]] markup + copy/compose modes + WPM sweep
    const draftPlan = compileText(
      'Hello world. We need [[draft:quick hack => clean architecture]] today!',
      { draftMarkup: true, typoRate: 0.05, seed: 11 },
    );
    verifyFinalConservation(draftPlan);

    const composeTimings = await provider.predictTimings(draftPlan.steps, {
      seed: 101,
      targetWpm: 110,
      taskMode: 'compose',
    });
    const copyTimings = await provider.predictTimings(draftPlan.steps, {
      seed: 101,
      targetWpm: 45,
      taskMode: 'copy',
    });
    assert.equal(composeTimings.length, draftPlan.steps.length);
    assert.equal(copyTimings.length, draftPlan.steps.length);
    assert.deepEqual(composeTimings, enforceTimingConstraints(draftPlan.steps, composeTimings));
    assert.deepEqual(copyTimings, enforceTimingConstraints(draftPlan.steps, copyTimings));
    assert.notDeepEqual(composeTimings, copyTimings);
  } finally {
    await provider.dispose();
  }
});

test('OnnxRhythmCore applies EMA target-speed anchoring after step 0 when emaAnchorBeta > 0', async () => {
  const slowMdn = new Float32Array(48);
  for (let k = 0; k < 8; k++) {
    slowMdn[k * 6 + 0] = -Math.log(8);
    slowMdn[k * 6 + 1] = Math.log(500);
    slowMdn[k * 6 + 2] = Math.log(95);
    slowMdn[k * 6 + 3] = 0.05;
    slowMdn[k * 6 + 4] = 0.05;
    slowMdn[k * 6 + 5] = 0.0;
  }

  function makeCapturingRunner(emas) {
    return {
      async runStep(input) {
        emas.push(input.contFeats[27]);
        return {
          mdnParams: slowMdn,
          presentK: new Float32Array(input.pastK.length),
          presentV: new Float32Array(input.pastV.length),
        };
      },
    };
  }

  const steps = compileText('hello', { linear: true }).steps;
  const emasUnanchored = [];
  const emasAnchored = [];
  await new OnnxRhythmCore(makeCapturingRunner(emasUnanchored), spec).predictTimings(steps, {
    seed: 12,
    targetWpm: 100,
    emaAnchorBeta: 0,
  });
  await new OnnxRhythmCore(makeCapturingRunner(emasAnchored), spec).predictTimings(steps, {
    seed: 12,
    targetWpm: 100,
    emaAnchorBeta: DEFAULT_EMA_ANCHOR_BETA,
  });

  const ema0 = emasUnanchored[0];
  assert.equal(emasAnchored[0], ema0);
  // Slow predicted IKIs (~500ms) push EMA upward (> ema0), and anchoring pulls EMA back toward ema0.
  for (let t = 1; t < steps.length; t++) {
    assert.ok(emasUnanchored[t] > ema0);
    assert.ok(emasAnchored[t] < emasUnanchored[t]);
    assert.ok(Math.abs(emasAnchored[t] - ema0) < Math.abs(emasUnanchored[t] - ema0));
  }
});

function computeActiveWpm(ikis) {
  const motor = ikis.filter((v) => v >= 20 && v <= 1000).sort((a, b) => a - b);
  assert.ok(motor.length > 0, 'Expected motor IKIs in [20, 1000]ms');
  const mid = Math.floor(motor.length / 2);
  const med = motor.length % 2 === 1 ? motor[mid] : (motor[mid - 1] + motor[mid]) / 2;
  return Math.max(20, Math.min(180, 12000 / med));
}

test('NodeOnnxRhythmProvider loads production models/rhythm-1m.onnx with conserved, monotonic WPM steering', async () => {
  assert.ok(existsSync(productionOnnxPath), `Production ONNX model missing at ${productionOnnxPath}`);
  const provider = await NodeOnnxRhythmProvider.create({ modelPath: productionOnnxPath });
  try {
    const planA = await provider.predictTimings(PLAN, { seed: 2026, targetWpm: 72, taskMode: 'compose' });
    const planB = await provider.predictTimings(PLAN, { seed: 2026, targetWpm: 72, taskMode: 'compose' });
    const planDiff = await provider.predictTimings(PLAN, { seed: 2027, targetWpm: 72, taskMode: 'compose' });
    assert.deepEqual(planA, planB);
    assert.notDeepEqual(planA, planDiff);
    assert.deepEqual(planA, enforceTimingConstraints(PLAN, planA));

    const passage = compileText(
      'The morning commute felt unusually quiet today, even though the train arrived behind schedule. ' +
      'When teams [[draft:rush the design => skip clear boundaries]], subtle bugs appear months later. ' +
      'Writers pause at clause boundaries and accelerate smoothly across familiar words.',
      { draftMarkup: true, typoRate: 0.03, seed: 42 },
    );
    verifyFinalConservation(passage);

    const targets = [40, 60, 80, 100, 120];
    const observed = [];
    for (const targetWpm of targets) {
      const timings = await provider.predictTimings(passage.steps, {
        seed: 5000 + targetWpm,
        targetWpm,
        taskMode: 'compose',
      });
      assert.equal(timings.length, passage.steps.length);
      assert.deepEqual(timings, enforceTimingConstraints(passage.steps, timings));
      observed.push(computeActiveWpm(timings.slice(1).map((t) => t.ikiMs)));
    }

    for (let i = 1; i < observed.length; i++) {
      assert.ok(
        observed[i] > observed[i - 1],
        `Expected monotonic WPM steering across ${targets.join('/')}, got ${observed.map((x) => x.toFixed(1)).join('/')}`,
      );
    }
    assert.ok(observed[1] >= 48, `Expected 60 WPM compose not to collapse, got ${observed[1].toFixed(1)}`);
    assert.ok(observed[2] >= 65, `Expected 80 WPM compose not to collapse, got ${observed[2].toFixed(1)}`);
  } finally {
    await provider.dispose();
  }
});

test('OffscreenOnnxRhythmProvider enforces constraints on success and falls back cleanly on timeout or error', async () => {
  const steps = compileText('Abc', { linear: true }).steps;

  // 1. Success path: validates timings, applies enforceTimingConstraints, emits onnx status
  const okStatuses = [];
  let ensuredCount = 0;
  const okProvider = new OffscreenOnnxRhythmProvider({
    defaultOptions: { targetWpm: 80, taskMode: 'compose', seed: 11 },
    ensureDocument: async () => {
      ensuredCount++;
    },
    sendRequest: async () => ({
      ok: true,
      // 'A' (shifted) -> 'b' (unshifted, iki=50): dwellMs=49 must be clamped to 44
      timings: [
        { ikiMs: 120, dwellMs: 49 },
        { ikiMs: 50, dwellMs: 85 },
        { ikiMs: 95, dwellMs: 90 },
      ],
      elapsedMs: 14.2,
      loadMs: 65.5,
    }),
    onStatus: (status) => okStatuses.push(status),
  });
  const okTimings = await okProvider.predictTimings(steps);
  assert.equal(ensuredCount, 1);
  assert.equal(okTimings[0].dwellMs, 44);
  assert.deepEqual(okTimings, enforceTimingConstraints(steps, okTimings));
  assert.deepEqual(okStatuses, [
    { requested: 'onnx', active: 'onnx', elapsedMs: 14.2, loadMs: 65.5, fallbackReason: null },
  ]);

  // 2. Timeout path: triggers fallback cleanly within timeoutMs
  const timeoutStatuses = [];
  const timeoutProvider = new OffscreenOnnxRhythmProvider({
    timeoutMs: 25,
    ensureDocument: async () => undefined,
    sendRequest: () => new Promise(() => {}),
    fallback: new HeuristicRhythmProvider({ seed: 7, targetWpm: 72 }),
    onStatus: (status) => timeoutStatuses.push(status),
  });
  const timeoutTimings = await timeoutProvider.predictTimings(steps);
  assert.equal(timeoutTimings.length, steps.length);
  assert.deepEqual(timeoutTimings, enforceTimingConstraints(steps, timeoutTimings));
  assert.equal(timeoutStatuses.length, 1);
  assert.equal(timeoutStatuses[0].active, 'heuristic');
  assert.match(timeoutStatuses[0].fallbackReason, /超时/);

  // 3. Error / invalid output / document creation failure paths
  for (const scenario of [
    {
      name: 'worker error',
      ensureDocument: async () => undefined,
      sendRequest: async () => ({ ok: false, error: 'WASM OOM' }),
      expectMatch: /WASM OOM/,
    },
    {
      name: 'invalid length',
      ensureDocument: async () => undefined,
      sendRequest: async () => ({ ok: true, timings: [{ ikiMs: 100, dwellMs: 80 }], elapsedMs: 1, loadMs: 0 }),
      expectMatch: /长度|数值无效/,
    },
    {
      name: 'ensureDocument throws',
      ensureDocument: async () => {
        throw new Error('offscreen unavailable');
      },
      sendRequest: async () => {
        throw new Error('should not be called');
      },
      expectMatch: /offscreen unavailable/,
    },
  ]) {
    const statuses = [];
    const provider = new OffscreenOnnxRhythmProvider({
      ensureDocument: scenario.ensureDocument,
      sendRequest: scenario.sendRequest,
      fallback: new HeuristicRhythmProvider({ seed: 19 }),
      onStatus: (status) => statuses.push(status),
    });
    const out = await provider.predictTimings(steps);
    assert.equal(out.length, steps.length, scenario.name);
    assert.equal(statuses.length, 1, scenario.name);
    assert.equal(statuses[0].active, 'heuristic', scenario.name);
    assert.match(statuses[0].fallbackReason, scenario.expectMatch, scenario.name);
  }
});
