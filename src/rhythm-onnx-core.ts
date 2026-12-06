import { enforceTimingConstraints } from './rhythm.ts';
import type { RhythmPredictOptions, RhythmProvider, StepTiming } from './rhythm.ts';
import {
  CAT_FEATURE_DIM,
  CONT_FEATURE_DIM,
  clampNumber,
  computeInitialEma,
  extractStaticModelFeatures,
} from './rhythm-features.ts';
import type { CompiledModelSpec } from './rhythm-features.ts';
import type { Step } from './trajectory.ts';

export interface OnnxStepInput {
  readonly catIds: BigInt64Array; // [1, 12]
  readonly contFeats: Float32Array; // [1, 28]
  readonly pastK: Float32Array; // [4, 1, 4, 128, 32]
  readonly pastV: Float32Array; // [4, 1, 4, 128, 32]
  readonly attnMask: Float32Array; // [1, 1, 1, 129]
}

export interface OnnxStepOutput {
  readonly mdnParams: Float32Array; // [1, 48]
  readonly presentK: Float32Array; // [4, 1, 4, 128, 32]
  readonly presentV: Float32Array; // [4, 1, 4, 128, 32]
}

export interface OnnxStepRunner {
  runStep(input: OnnxStepInput): Promise<OnnxStepOutput>;
}

export interface SampleStepContext {
  readonly boundaryId: number;
  readonly isPhraseRevisionBs: number;
  readonly consecBs: number;
  readonly targetWpm: number;
  readonly taskMode: 'copy' | 'compose';
  readonly temperaturePi?: number;
  readonly temperatureSigma?: number;
  readonly maxPauseMs?: number;
}

export function createMulberry32(seed?: number): () => number {
  let state = (seed === undefined ? (Date.now() ^ Math.floor(Math.random() * 0x100000000)) : seed) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleTruncatedStandardNormal(rng: () => number, zClip: number): number {
  let z = 0.0;
  for (let attempt = 0; attempt < 8; attempt++) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    if (z >= -zClip && z <= zClip) {
      return z;
    }
  }
  return clampNumber(z, -zClip, zClip);
}

export function sampleMdnStep(
  mdnParams: ArrayLike<number>,
  ctx: SampleStepContext,
  rng: () => number,
  spec: CompiledModelSpec,
): StepTiming {
  const sd = spec.samplerDefaults;
  const tauPi = Math.max(
    1e-3,
    ctx.temperaturePi ?? (ctx.taskMode === 'copy' ? sd.tau_pi_copy : sd.tau_pi_compose),
  );
  const tauSigma = ctx.temperatureSigma ?? sd.tau_sigma;
  const pMin = sd.p_min;
  const zClip = sd.z_clip;
  const maxPauseMs = ctx.maxPauseMs ?? sd.max_pause_ms;
  const numComp = spec.mdn.num_components;

  const scaled = new Float64Array(numComp);
  let maxLogit = -Infinity;
  for (let k = 0; k < numComp; k++) {
    const v = (mdnParams[k * 6] ?? 0) / tauPi;
    scaled[k] = v;
    if (v > maxLogit) maxLogit = v;
  }

  const probs = new Float64Array(numComp);
  let expSum = 0.0;
  for (let k = 0; k < numComp; k++) {
    const e = Math.exp(scaled[k]! - maxLogit);
    probs[k] = e;
    expSum += e;
  }
  for (let k = 0; k < numComp; k++) {
    probs[k] = probs[k]! / expSum;
  }

  const pruned = new Float64Array(numComp);
  let prunedSum = 0.0;
  let bestK = 0;
  let bestP = -1.0;
  for (let k = 0; k < numComp; k++) {
    const p = probs[k]!;
    if (p > bestP) {
      bestP = p;
      bestK = k;
    }
    if (p >= pMin) {
      pruned[k] = p;
      prunedSum += p;
    }
  }
  if (prunedSum <= 0.0) {
    pruned[bestK] = 1.0;
  } else {
    for (let k = 0; k < numComp; k++) {
      pruned[k] = pruned[k]! / prunedSum;
    }
  }

  const r = rng();
  let acc = 0.0;
  let chosenK = numComp - 1;
  for (let k = 0; k < numComp; k++) {
    acc += pruned[k]!;
    if (r <= acc) {
      chosenK = k;
      break;
    }
  }

  const base = chosenK * 6;
  const muI = mdnParams[base + 1] ?? 5.0;
  const muD = mdnParams[base + 2] ?? 4.6;
  const sigmaI = mdnParams[base + 3] ?? 0.2;
  const sigmaD = mdnParams[base + 4] ?? 0.15;
  const rho = mdnParams[base + 5] ?? 0.0;

  const z1 = sampleTruncatedStandardNormal(rng, zClip);
  const z2 = sampleTruncatedStandardNormal(rng, zClip);

  const logIki = muI + tauSigma * sigmaI * z1;
  const logDwell = muD + tauSigma * sigmaD * (rho * z1 + Math.sqrt(Math.max(0.0, 1.0 - rho * rho)) * z2);

  const ikiRaw = Math.exp(logIki);
  const dwellRaw = Math.exp(logDwell);

  const dwellMs = clampNumber(dwellRaw, sd.dwell_min_ms, sd.dwell_max_ms);

  const norm = spec.norm;
  const clampedWpm = clampNumber(ctx.targetWpm, norm.wpm_min, norm.wpm_max);
  const refIki = norm.wpm_ms_num / clampedWpm;

  let ikiCap: number;
  if (ctx.consecBs >= 2) {
    ikiCap = sd.bs_repeat_iki_cap_ms;
  } else if (ctx.boundaryId === 3 || ctx.boundaryId === 4 || ctx.isPhraseRevisionBs >= 0.5) {
    ikiCap = maxPauseMs;
  } else if (ctx.boundaryId === 1 || ctx.boundaryId === 5 || ctx.boundaryId === 6 || ctx.consecBs === 1) {
    ikiCap = Math.max(sd.boundary_iki_cap_min_ms, sd.boundary_iki_cap_mult * refIki);
  } else {
    ikiCap = Math.max(sd.default_iki_cap_min_ms, sd.default_iki_cap_mult * refIki);
  }

  const ikiMs = clampNumber(ikiRaw, sd.iki_min_ms, ikiCap);
  return { ikiMs, dwellMs };
}

export const DEFAULT_EMA_ANCHOR_BETA = 0.25;

export class OnnxRhythmCore implements RhythmProvider {
  readonly name = 'onnx-core';
  private readonly runner: OnnxStepRunner;
  private readonly spec: CompiledModelSpec;
  private readonly defaults: RhythmPredictOptions;

  constructor(runner: OnnxStepRunner, spec: CompiledModelSpec, defaults: RhythmPredictOptions = {}) {
    this.runner = runner;
    this.spec = spec;
    this.defaults = defaults;
  }

  async predictTimings(steps: readonly Step[], options: RhythmPredictOptions = {}): Promise<StepTiming[]> {
    if (steps.length === 0) return [];

    const taskMode = options.taskMode ?? this.defaults.taskMode ?? 'compose';
    const targetWpm = options.targetWpm ?? this.defaults.targetWpm ?? 72;
    const seed = options.seed ?? this.defaults.seed;
    const temperaturePi = options.temperaturePi ?? this.defaults.temperaturePi;
    const temperatureSigma = options.temperatureSigma ?? this.defaults.temperatureSigma;
    const maxPauseMs = options.maxPauseMs ?? this.defaults.maxPauseMs;
    const emaAnchorBeta = clampNumber(
      options.emaAnchorBeta ?? this.defaults.emaAnchorBeta ?? DEFAULT_EMA_ANCHOR_BETA,
      0.0,
      1.0,
    );

    const { catIds, contFeats } = extractStaticModelFeatures(steps, this.spec, {
      taskMode,
      targetWpm,
    });

    const cfg = this.spec.modelConfig;
    const norm = this.spec.norm;
    const w = cfg.infer_window;
    const kvLen = cfg.n_layers * 1 * cfg.n_heads * w * cfg.head_dim;

    let pastK: Float32Array = new Float32Array(kvLen);
    let pastV: Float32Array = new Float32Array(kvLen);
    const attnMask = new Float32Array(w + 1);
    attnMask.fill(-1e4);
    attnMask[w] = 0.0;

    const catStep = new BigInt64Array(CAT_FEATURE_DIM);
    const contStep = new Float32Array(CONT_FEATURE_DIM);
    const rng = createMulberry32(seed);

    let prevLogIki = 0.0;
    let prevLogDwell = 0.0;
    let prevRollover = 0.0;
    let prevDwellMs = 0.0;
    const ema0 = computeInitialEma(targetWpm, this.spec);
    let ema = ema0;
    let consecBs = 0;

    const rawTimings: StepTiming[] = [];

    for (let t = 0; t < steps.length; t++) {
      const catBase = t * CAT_FEATURE_DIM;
      for (let c = 0; c < CAT_FEATURE_DIM; c++) {
        catStep[c] = BigInt(catIds[catBase + c]!);
      }

      const contBase = t * CONT_FEATURE_DIM;
      contStep.set(contFeats.subarray(contBase, contBase + CONT_FEATURE_DIM));
      contStep[24] = prevLogIki;
      contStep[25] = prevLogDwell;
      contStep[26] = prevRollover;
      contStep[27] = ema;

      const out = await this.runner.runStep({
        catIds: catStep,
        contFeats: contStep,
        pastK,
        pastV,
        attnMask,
      });

      const step = steps[t]!;
      if (step.kind === 'backspace') consecBs++;
      else consecBs = 0;

      const boundaryId = catIds[catBase + 10]!;
      const isPhraseRevisionBs = contStep[21]!;
      const sampled = sampleMdnStep(
        out.mdnParams,
        {
          boundaryId,
          isPhraseRevisionBs,
          consecBs,
          targetWpm,
          taskMode,
          temperaturePi,
          temperatureSigma,
          maxPauseMs,
        },
        rng,
        this.spec,
      );
      rawTimings.push(sampled);

      prevLogIki =
        (Math.log(clampNumber(sampled.ikiMs, norm.iki_min, norm.iki_max)) - norm.iki_log_mean) /
        norm.iki_log_std;
      prevLogDwell =
        (Math.log(clampNumber(sampled.dwellMs, norm.dwell_min, norm.dwell_max)) - norm.dwell_log_mean) /
        norm.dwell_log_std;
      prevRollover = t >= 1 && prevDwellMs > sampled.ikiMs ? 1.0 : 0.0;
      ema = norm.ema_decay * ema + norm.ema_alpha * prevLogIki;
      if (emaAnchorBeta > 0.0) {
        ema = (1.0 - emaAnchorBeta) * ema + emaAnchorBeta * ema0;
      }
      prevDwellMs = sampled.dwellMs;

      if (t < w) {
        attnMask[w - 1 - t] = 0.0;
      }
      pastK = out.presentK;
      pastV = out.presentV;
    }

    return enforceTimingConstraints(steps, rawTimings);
  }
}
