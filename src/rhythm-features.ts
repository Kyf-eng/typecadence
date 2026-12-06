import type { KeyTiming, Step } from './trajectory.ts';

export interface ModelConfigSpec {
  readonly n_layers: number;
  readonly d_model: number;
  readonly n_heads: number;
  readonly head_dim: number;
  readonly d_ff: number;
  readonly cond_dim: number;
  readonly infer_window: number;
  readonly train_seq_len: number;
  readonly mdn_components: number;
  readonly alibi_slopes: readonly number[];
  readonly expected_param_count: number;
}

export interface NormalizationSpec {
  readonly dist_scale: number;
  readonly dx_scale: number;
  readonly dy_scale: number;
  readonly key_y_center: number;
  readonly key_y_scale: number;
  readonly word_len_cap: number;
  readonly sentence_pos_cap: number;
  readonly consec_bs_cap: number;
  readonly will_be_deleted_window: number;
  readonly phrase_rev_bs_min_len: number;
  readonly wpm_min: number;
  readonly wpm_max: number;
  readonly wpm_ref: number;
  readonly wpm_ms_num: number;
  readonly iki_min: number;
  readonly iki_max: number;
  readonly iki_log_mean: number;
  readonly iki_log_std: number;
  readonly dwell_min: number;
  readonly dwell_max: number;
  readonly dwell_log_mean: number;
  readonly dwell_log_std: number;
  readonly ema_decay: number;
  readonly ema_alpha: number;
}

export interface MdnSpec {
  readonly num_components: number;
  readonly params_per_component: number;
  readonly param_order: readonly string[];
  readonly mu_i_center: number;
  readonly mu_i_scale: number;
  readonly mu_d_center: number;
  readonly mu_d_scale: number;
  readonly sigma_min_i: number;
  readonly sigma_max_i: number;
  readonly sigma_min_d: number;
  readonly sigma_max_d: number;
  readonly rho_max: number;
  readonly init_mu_i_ms: readonly number[];
  readonly init_mu_d_ms: readonly number[];
}

export interface SamplerDefaultsSpec {
  readonly tau_pi_compose: number;
  readonly tau_pi_copy: number;
  readonly tau_sigma: number;
  readonly p_min: number;
  readonly z_clip: number;
  readonly max_pause_ms: number;
  readonly dwell_min_ms: number;
  readonly dwell_max_ms: number;
  readonly iki_min_ms: number;
  readonly bs_repeat_iki_cap_ms: number;
  readonly boundary_iki_cap_min_ms: number;
  readonly boundary_iki_cap_mult: number;
  readonly default_iki_cap_min_ms: number;
  readonly default_iki_cap_mult: number;
}

export interface ModelSpec {
  readonly spec_version: string;
  readonly model_config: ModelConfigSpec;
  readonly key_vocab: readonly string[];
  readonly hand_vocab: readonly string[];
  readonly ansi_key_hand: Readonly<Record<string, string>>;
  readonly finger_vocab: readonly string[];
  readonly ansi_key_finger: Readonly<Record<string, string>>;
  readonly ansi_key_coords: Readonly<Record<string, readonly [number, number]>>;
  readonly char_class_vocab: readonly string[];
  readonly boundary_vocab: readonly string[];
  readonly task_mode_vocab: readonly string[];
  readonly cat_feature_names: readonly string[];
  readonly cont_feature_names: readonly string[];
  readonly char_to_physical: Readonly<Record<string, { readonly code: string; readonly shifted: number }>>;
  readonly legacy_keycode_to_ansi: Readonly<Record<string, string>>;
  readonly kupa_alias_to_ansi: Readonly<Record<string, string>>;
  readonly modifier_codes: readonly string[];
  readonly modifier_keycodes: readonly number[];
  readonly sentence_punct_chars: readonly string[];
  readonly normalization: NormalizationSpec;
  readonly mdn: MdnSpec;
  readonly sampler_defaults: SamplerDefaultsSpec;
}

export interface CompiledModelSpec {
  readonly raw: ModelSpec;
  readonly keyToId: ReadonlyMap<string, number>;
  readonly handToId: ReadonlyMap<string, number>;
  readonly fingerToId: ReadonlyMap<string, number>;
  readonly taskModeToId: ReadonlyMap<string, number>;
  readonly keyIdToCode: readonly string[];
  readonly keyIdToCoords: readonly (readonly [number, number] | null)[];
  readonly keyIdToHandId: Uint8Array;
  readonly keyIdToFingerId: Uint8Array;
  readonly charToPhysical: ReadonlyMap<string, { readonly code: string; readonly shifted: number }>;
  readonly norm: NormalizationSpec;
  readonly mdn: MdnSpec;
  readonly samplerDefaults: SamplerDefaultsSpec;
  readonly modelConfig: ModelConfigSpec;
}

export interface FeatureExtractOptions {
  readonly taskMode?: 'copy' | 'compose';
  readonly targetWpm?: number;
}

export interface ExtractedFeatureTensors {
  readonly numSteps: number;
  readonly catIds: Int32Array; // [numSteps * 12]
  readonly contFeats: Float32Array; // [numSteps * 28]
}

export const CAT_FEATURE_DIM = 12;
export const CONT_FEATURE_DIM = 28;

const RE_SENT_PUNCT_BEFORE = /[.!?;:]\s*$/;
const RE_CLAUSE_PUNCT_BEFORE = /[,—\-]\s+$/;
const SENTENCE_SPLIT_CHARS = ['\n', '.', '!', '?', ';', ':'] as const;

export function compileModelSpec(raw: ModelSpec): CompiledModelSpec {
  const keyToId = new Map<string, number>();
  raw.key_vocab.forEach((code, idx) => keyToId.set(code, idx));

  const handToId = new Map<string, number>();
  raw.hand_vocab.forEach((hand, idx) => handToId.set(hand, idx));

  const fingerToId = new Map<string, number>();
  raw.finger_vocab.forEach((finger, idx) => fingerToId.set(finger, idx));

  const taskModeToId = new Map<string, number>();
  raw.task_mode_vocab.forEach((mode, idx) => taskModeToId.set(mode, idx));

  const keyCount = raw.key_vocab.length;
  const keyIdToCoords: (readonly [number, number] | null)[] = [];
  const keyIdToHandId = new Uint8Array(keyCount);
  const keyIdToFingerId = new Uint8Array(keyCount);

  for (let kid = 0; kid < keyCount; kid++) {
    const code = raw.key_vocab[kid]!;
    if (kid < 4) {
      keyIdToCoords.push(null);
      keyIdToHandId[kid] = 0;
      keyIdToFingerId[kid] = 0;
    } else {
      const coords = raw.ansi_key_coords[code];
      if (!coords) throw new Error(`Missing ansi_key_coords for ${code}`);
      keyIdToCoords.push([coords[0], coords[1]]);
      const hand = raw.ansi_key_hand[code];
      const finger = raw.ansi_key_finger[code];
      if (!hand || !finger) throw new Error(`Missing hand/finger mapping for ${code}`);
      keyIdToHandId[kid] = handToId.get(hand) ?? 0;
      keyIdToFingerId[kid] = fingerToId.get(finger) ?? 0;
    }
  }

  const charToPhysical = new Map<string, { readonly code: string; readonly shifted: number }>();
  for (const [ch, info] of Object.entries(raw.char_to_physical)) {
    charToPhysical.set(ch, { code: info.code, shifted: info.shifted });
  }

  return {
    raw,
    keyToId,
    handToId,
    fingerToId,
    taskModeToId,
    keyIdToCode: raw.key_vocab,
    keyIdToCoords,
    keyIdToHandId,
    keyIdToFingerId,
    charToPhysical,
    norm: raw.normalization,
    mdn: raw.mdn,
    samplerDefaults: raw.sampler_defaults,
    modelConfig: raw.model_config,
  };
}

export function clampNumber(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function isAsciiAlnumCode(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

export function classifyCharClass(keyId: number, isShifted: number, spec: CompiledModelSpec): number {
  if (keyId < 4) return 0; // PAD_OR_UNK
  const code = spec.keyIdToCode[keyId]!;
  if (code === 'Backspace') return 6; // BACKSPACE
  if (code === 'Enter') return 5; // ENTER
  if (code === 'Space') return 4; // SPACE
  if (code.startsWith('Key')) return isShifted !== 0 ? 2 : 1; // UPPER_ALPHA / LOWER_ALPHA
  if (code.startsWith('Digit') && isShifted === 0) return 3; // DIGIT
  if (
    (code === 'Period' && isShifted === 0) ||
    (code === 'Digit1' && isShifted !== 0) ||
    (code === 'Slash' && isShifted !== 0) ||
    code === 'Semicolon'
  ) {
    return 7; // SENTENCE_PUNCT
  }
  return 8; // OTHER_PUNCT
}

export function classifyBoundary(kind: Step['kind'], charClassId: number, before: string): number {
  if (kind === 'backspace' || charClassId === 6) return 0; // BACKSPACING
  if (kind === 'enter' || charClassId === 5) return 1; // NEWLINE
  if (charClassId === 4) return 2; // WHITESPACE
  if (before === '' || before.endsWith('\n')) return 3; // SEQ_OR_PARA_START
  const isPunct = charClassId === 7 || charClassId === 8;
  if (!isPunct && RE_SENT_PUNCT_BEFORE.test(before)) return 4; // AFTER_SENT_PUNCT
  if (!isPunct && RE_CLAUSE_PUNCT_BEFORE.test(before)) return 5; // AFTER_CLAUSE_PUNCT
  if (
    (charClassId === 1 || charClassId === 2 || charClassId === 3) &&
    !(before.length > 0 && isAsciiAlnumCode(before.charCodeAt(before.length - 1)))
  ) {
    return 6; // WORD_START
  }
  return 7; // WORD_MIDDLE_OR_PUNCT
}

export function charsSinceSentenceStart(before: string): number {
  let lastIdx = -1;
  for (const delim of SENTENCE_SPLIT_CHARS) {
    const idx = before.lastIndexOf(delim);
    if (idx > lastIdx) lastIdx = idx;
  }
  const tail = before.slice(lastIdx + 1);
  let start = 0;
  while (start < tail.length && (tail[start] === ' ' || tail[start] === '\t')) {
    start++;
  }
  return tail.length - start;
}

export function computeInitialEma(targetWpm: number, spec: CompiledModelSpec): number {
  const n = spec.norm;
  const clamped = clampNumber(targetWpm, n.wpm_min, n.wpm_max);
  return (Math.log(n.wpm_ms_num / clamped) - n.iki_log_mean) / n.iki_log_std;
}

function resolveStepKey(step: Step, spec: CompiledModelSpec): { keyId: number; isShifted: number } {
  if (step.kind === 'backspace') {
    return { keyId: spec.keyToId.get('Backspace') ?? 3, isShifted: 0 };
  }
  if (step.kind === 'enter') {
    return { keyId: spec.keyToId.get('Enter') ?? 3, isShifted: 0 };
  }
  const mapped = spec.charToPhysical.get(step.character);
  if (mapped) {
    return { keyId: spec.keyToId.get(mapped.code) ?? 3, isShifted: mapped.shifted };
  }
  return { keyId: 3, isShifted: 0 };
}

export function extractStaticModelFeatures(
  steps: readonly Step[],
  spec: CompiledModelSpec,
  options: FeatureExtractOptions = {},
): ExtractedFeatureTensors {
  const nSteps = steps.length;
  const catIds = new Int32Array(nSteps * CAT_FEATURE_DIM);
  const contFeats = new Float32Array(nSteps * CONT_FEATURE_DIM);
  if (nSteps === 0) {
    return { numSteps: 0, catIds, contFeats };
  }

  const taskModeId = spec.taskModeToId.get(options.taskMode ?? 'compose') ?? 1;
  const norm = spec.norm;
  const rawWpm = options.targetWpm ?? norm.wpm_ref;
  const clampedWpm = clampNumber(rawWpm, norm.wpm_min, norm.wpm_max);
  const targetLogWpm = Math.log(clampedWpm / norm.wpm_ref);
  const ema0 = computeInitialEma(clampedWpm, spec);

  const keyIds = new Int32Array(nSteps);
  const shiftedArr = new Uint8Array(nSteps);
  const handIds = new Uint8Array(nSteps);
  const fingerIds = new Uint8Array(nSteps);
  const charClasses = new Uint8Array(nSteps);
  const boundaries = new Uint8Array(nSteps);
  const isAlnum = new Uint8Array(nSteps);

  for (let t = 0; t < nSteps; t++) {
    const step = steps[t]!;
    const resolved = resolveStepKey(step, spec);
    const kid = resolved.keyId;
    const shifted = resolved.isShifted;
    const cc = classifyCharClass(kid, shifted, spec);
    const bd = classifyBoundary(step.kind, cc, step.before);
    keyIds[t] = kid;
    shiftedArr[t] = shifted;
    handIds[t] = spec.keyIdToHandId[kid] ?? 0;
    fingerIds[t] = spec.keyIdToFingerId[kid] ?? 0;
    charClasses[t] = cc;
    boundaries[t] = bd;
    isAlnum[t] = cc === 1 || cc === 2 || cc === 3 ? 1 : 0;
  }

  // Deterministic stack simulation for will_be_deleted and is_phrase_revision_bs.
  const willBeDeleted = new Float32Array(nSteps);
  const isPhraseRevisionBs = new Float32Array(nSteps);
  const consecBsArr = new Int32Array(nSteps);

  const charStack: { t: number; ch: string }[] = [];
  const bsRuns: { start: number; end: number; deletesSpace: boolean }[] = [];
  let runStart = -1;
  let runDeletesSpace = false;
  let consecBs = 0;

  const delWindow = norm.will_be_deleted_window;
  const minRevLen = norm.phrase_rev_bs_min_len;

  for (let t = 0; t < nSteps; t++) {
    const step = steps[t]!;
    if (step.kind === 'backspace') {
      consecBs++;
      consecBsArr[t] = consecBs;
      if (runStart === -1) {
        runStart = t;
        runDeletesSpace = false;
      }
      const popped = charStack.pop();
      if (popped) {
        if (t - popped.t <= delWindow) {
          willBeDeleted[popped.t] = 1.0;
        }
        if (popped.ch === ' ') {
          runDeletesSpace = true;
        }
      }
    } else {
      if (runStart !== -1) {
        bsRuns.push({ start: runStart, end: t, deletesSpace: runDeletesSpace });
        runStart = -1;
        runDeletesSpace = false;
      }
      consecBs = 0;
      consecBsArr[t] = 0;
      if (step.kind === 'enter') {
        charStack.push({ t, ch: '\n' });
      } else {
        charStack.push({ t, ch: step.character });
      }
    }
  }
  if (runStart !== -1) {
    bsRuns.push({ start: runStart, end: nSteps, deletesSpace: runDeletesSpace });
  }

  for (const run of bsRuns) {
    const burstLen = run.end - run.start;
    const hasCogHint = steps[run.start]!.pauseHint === 'cognitive';
    if (burstLen >= minRevLen || run.deletesSpace || hasCogHint) {
      isPhraseRevisionBs[run.start] = 1.0;
    }
  }

  const wordLenCap = norm.word_len_cap;
  const sentPosCap = norm.sentence_pos_cap;
  const consecBsCap = norm.consec_bs_cap;
  const logWordDenom = Math.log(1.0 + wordLenCap);
  const logSentDenom = Math.log(1.0 + sentPosCap);
  const logBsDenom = Math.log(1.0 + consecBsCap);

  for (let t = 0; t < nSteps; t++) {
    const step = steps[t]!;
    const kid = keyIds[t]!;
    const pkid = t === 0 ? 1 : keyIds[t - 1]!;
    const nkid = t === nSteps - 1 ? 2 : keyIds[t + 1]!;

    const hid = handIds[t]!;
    const phid = t === 0 ? 0 : handIds[t - 1]!;
    const nhid = t === nSteps - 1 ? 0 : handIds[t + 1]!;

    const fid = fingerIds[t]!;
    const pfid = t === 0 ? 0 : fingerIds[t - 1]!;
    const nfid = t === nSteps - 1 ? 0 : fingerIds[t + 1]!;

    const catBase = t * CAT_FEATURE_DIM;
    catIds[catBase + 0] = kid;
    catIds[catBase + 1] = pkid;
    catIds[catBase + 2] = nkid;
    catIds[catBase + 3] = hid;
    catIds[catBase + 4] = phid;
    catIds[catBase + 5] = nhid;
    catIds[catBase + 6] = fid;
    catIds[catBase + 7] = pfid;
    catIds[catBase + 8] = nfid;
    catIds[catBase + 9] = charClasses[t]!;
    catIds[catBase + 10] = boundaries[t]!;
    catIds[catBase + 11] = taskModeId;

    const coords = spec.keyIdToCoords[kid] ?? null;
    const pcoords = t > 0 ? (spec.keyIdToCoords[pkid] ?? null) : null;
    const ncoords = t < nSteps - 1 ? (spec.keyIdToCoords[nkid] ?? null) : null;

    let distPrev = 0.0;
    let dxPrev = 0.0;
    let dyPrev = 0.0;
    if (coords !== null && pcoords !== null) {
      const dx = coords[0] - pcoords[0];
      const dy = coords[1] - pcoords[1];
      distPrev = Math.hypot(dx, dy) / norm.dist_scale;
      dxPrev = dx / norm.dx_scale;
      dyPrev = dy / norm.dy_scale;
    }

    let distNext = 0.0;
    if (coords !== null && ncoords !== null) {
      distNext = Math.hypot(ncoords[0] - coords[0], ncoords[1] - coords[1]) / norm.dist_scale;
    }

    const keyYNorm = coords !== null ? (coords[1] - norm.key_y_center) / norm.key_y_scale : 0.0;

    const sameHandPrev = t > 0 && (hid === 1 || hid === 2) && phid === hid ? 1.0 : 0.0;
    const sameHandNext = t < nSteps - 1 && (hid === 1 || hid === 2) && nhid === hid ? 1.0 : 0.0;
    const sameFingerPrev = t > 0 && fid !== 0 && fid !== 5 && pfid === fid ? 1.0 : 0.0;
    const sameFingerNext = t < nSteps - 1 && fid !== 0 && fid !== 5 && nfid === fid ? 1.0 : 0.0;
    const sameKeyPrev = t > 0 && kid >= 4 && pkid === kid ? 1.0 : 0.0;
    const sameKeyNext = t < nSteps - 1 && kid >= 4 && nkid === kid ? 1.0 : 0.0;

    const sh = shiftedArr[t]!;
    const shPrevChg = t > 0 && sh !== shiftedArr[t - 1]! ? 1.0 : 0.0;
    const shNextChg = t < nSteps - 1 && sh !== shiftedArr[t + 1]! ? 1.0 : 0.0;

    let wordLenNorm = 0.0;
    let posInWordNorm = 0.0;
    let charsLeftNorm = 0.0;
    if (isAlnum[t] === 1) {
      const before = step.before;
      let posInWord = 0;
      for (let idxB = before.length - 1; idxB >= 0; idxB--) {
        if (!isAsciiAlnumCode(before.charCodeAt(idxB))) break;
        posInWord++;
      }
      let charsLeft = 0;
      for (let idxF = t + 1; idxF < nSteps; idxF++) {
        if (steps[idxF]!.kind !== 'character' || isAlnum[idxF] !== 1) break;
        charsLeft++;
      }
      const wordLen = posInWord + 1 + charsLeft;
      wordLenNorm = Math.log(1.0 + Math.min(wordLen, wordLenCap)) / logWordDenom;
      posInWordNorm = wordLen > 1 ? posInWord / (wordLen - 1) : 0.0;
      charsLeftNorm = Math.log(1.0 + Math.min(charsLeft, wordLenCap)) / logWordDenom;
    }

    const sentPos = charsSinceSentenceStart(step.before);
    const sentencePosNorm = Math.log(1.0 + Math.min(sentPos, sentPosCap)) / logSentDenom;
    const consecBsNorm = Math.log(1.0 + Math.min(consecBsArr[t]!, consecBsCap)) / logBsDenom;
    const isPostBs = t > 0 && steps[t - 1]!.kind === 'backspace' && step.kind !== 'backspace' ? 1.0 : 0.0;

    const contBase = t * CONT_FEATURE_DIM;
    contFeats[contBase + 0] = distPrev;
    contFeats[contBase + 1] = distNext;
    contFeats[contBase + 2] = dxPrev;
    contFeats[contBase + 3] = dyPrev;
    contFeats[contBase + 4] = keyYNorm;
    contFeats[contBase + 5] = sameHandPrev;
    contFeats[contBase + 6] = sameHandNext;
    contFeats[contBase + 7] = sameFingerPrev;
    contFeats[contBase + 8] = sameFingerNext;
    contFeats[contBase + 9] = sameKeyPrev;
    contFeats[contBase + 10] = sameKeyNext;
    contFeats[contBase + 11] = sh;
    contFeats[contBase + 12] = shPrevChg;
    contFeats[contBase + 13] = shNextChg;
    contFeats[contBase + 14] = wordLenNorm;
    contFeats[contBase + 15] = posInWordNorm;
    contFeats[contBase + 16] = charsLeftNorm;
    contFeats[contBase + 17] = sentencePosNorm;
    contFeats[contBase + 18] = consecBsNorm;
    contFeats[contBase + 19] = isPostBs;
    contFeats[contBase + 20] = willBeDeleted[t]!;
    contFeats[contBase + 21] = isPhraseRevisionBs[t]!;
    contFeats[contBase + 22] = targetLogWpm;
    contFeats[contBase + 23] = t === 0 ? 1.0 : 0.0;
    contFeats[contBase + 24] = 0.0;
    contFeats[contBase + 25] = 0.0;
    contFeats[contBase + 26] = 0.0;
    contFeats[contBase + 27] = ema0;
  }

  return { numSteps: nSteps, catIds, contFeats };
}

export function extractModelFeatures(
  steps: readonly Step[],
  spec: CompiledModelSpec,
  options: FeatureExtractOptions = {},
  timings?: readonly KeyTiming[],
): ExtractedFeatureTensors {
  const result = extractStaticModelFeatures(steps, spec, options);
  const nSteps = steps.length;
  if (nSteps === 0) return result;

  const resolvedTimings = timings ?? steps;
  if (resolvedTimings.length !== nSteps) {
    throw new Error(`Timing length mismatch: expected ${nSteps}, got ${resolvedTimings.length}`);
  }

  const norm = spec.norm;
  const targetWpm = options.targetWpm ?? norm.wpm_ref;
  let ema = computeInitialEma(targetWpm, spec);
  result.contFeats[24] = 0.0;
  result.contFeats[25] = 0.0;
  result.contFeats[26] = 0.0;
  result.contFeats[27] = ema;

  for (let t = 1; t < nSteps; t++) {
    const prevTiming = resolvedTimings[t - 1]!;
    const prevIki = clampNumber(prevTiming.ikiMs, norm.iki_min, norm.iki_max);
    const prevDwell = clampNumber(prevTiming.dwellMs, norm.dwell_min, norm.dwell_max);
    const prevLogIki = (Math.log(prevIki) - norm.iki_log_mean) / norm.iki_log_std;
    const prevLogDwell = (Math.log(prevDwell) - norm.dwell_log_mean) / norm.dwell_log_std;
    const prevRollover = t >= 2 && resolvedTimings[t - 2]!.dwellMs > prevTiming.ikiMs ? 1.0 : 0.0;
    ema = norm.ema_decay * ema + norm.ema_alpha * prevLogIki;

    const contBase = t * CONT_FEATURE_DIM;
    result.contFeats[contBase + 24] = prevLogIki;
    result.contFeats[contBase + 25] = prevLogDwell;
    result.contFeats[contBase + 26] = prevRollover;
    result.contFeats[contBase + 27] = ema;
  }

  return result;
}
