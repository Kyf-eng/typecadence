import type { RevisionLevel } from './shared.ts';

export type Key = { kind: 'character'; character: string } | { kind: 'enter' } | { kind: 'backspace' };
export type ActionSource = 'normal' | 'typo' | 'typo-correction' | 'draft' | 'draft-backspace' | 'draft-revision';
export type PauseHint = 'cognitive';
export type Action = Key & { ikiMs: number; dwellMs: number; source?: ActionSource; pauseHint?: PauseHint };
export type Step = Action & { before: string; after: string };

export interface TaskPlan {
  readonly text: string;
  readonly fixture: boolean;
  readonly steps: readonly Step[];
}

export interface TrajectoryOptions {
  fixture?: boolean;
  linear?: boolean;
  typoRate?: number;
  revisionLevel?: RevisionLevel;
  seed?: number;
  draftMarkup?: boolean;
}

export interface RevisionPreset {
  readonly typoRate: number;
  readonly skipAheadProb: number;
  readonly wordRestartProb: number;
  readonly crossWordProb: number;
}

export const REVISION_PRESETS: Record<RevisionLevel, RevisionPreset> = {
  none:   { typoRate: 0,     skipAheadProb: 0,     wordRestartProb: 0,     crossWordProb: 0     },
  low:    { typoRate: 0.036, skipAheadProb: 0.022, wordRestartProb: 0.015, crossWordProb: 0.018 },
  normal: { typoRate: 0.058, skipAheadProb: 0.052, wordRestartProb: 0.036, crossWordProb: 0.044 },
  high:   { typoRate: 0.082, skipAheadProb: 0.082, wordRestartProb: 0.056, crossWordProb: 0.068 },
};

const printable = /^[\x20-\x7e]$/;
export const PRINTABLE_ASCII = Array.from({ length: 95 }, (_, index) => String.fromCharCode(index + 0x20)).join('');

const DEFAULT_DWELL_MS = 55;

const QWERTY_NEIGHBORS: Record<string, readonly string[]> = {
  q: ['w', 'a'],
  w: ['q', 'e', 'a', 's'],
  e: ['w', 'r', 's', 'd'],
  r: ['e', 't', 'd', 'f'],
  t: ['r', 'y', 'f', 'g'],
  y: ['t', 'u', 'g', 'h'],
  u: ['y', 'i', 'h', 'j'],
  i: ['u', 'o', 'j', 'k'],
  o: ['i', 'p', 'k', 'l'],
  p: ['o', 'l'],
  a: ['q', 'w', 's', 'z'],
  s: ['q', 'w', 'e', 'a', 'd', 'z', 'x'],
  d: ['w', 'e', 'r', 's', 'f', 'x', 'c'],
  f: ['e', 'r', 't', 'd', 'g', 'c', 'v'],
  g: ['r', 't', 'y', 'f', 'h', 'v', 'b'],
  h: ['t', 'y', 'u', 'g', 'j', 'b', 'n'],
  j: ['y', 'u', 'i', 'h', 'k', 'n', 'm'],
  k: ['u', 'i', 'o', 'j', 'l', 'm'],
  l: ['i', 'o', 'p', 'k'],
  z: ['a', 's', 'x'],
  x: ['s', 'd', 'z', 'c'],
  c: ['d', 'f', 'x', 'v'],
  v: ['f', 'g', 'c', 'b'],
  b: ['g', 'h', 'v', 'n'],
  n: ['h', 'j', 'b', 'm'],
  m: ['j', 'k', 'n'],
};

const LEFT_HAND_LETTERS = new Set('qwertasdfgzxcvb'.split(''));
const TRANSPOSITION_BIGRAMS = new Set([
  'th', 'he', 'an', 'nd', 'te', 'er', 'in', 'on', 'ti', 'en', 're', 'es', 'or', 'nt',
  'is', 'it', 'al', 'ar', 'st', 'to', 'ha', 'ou', 'ea', 'hi', 'ng', 'se', 've', 'de', 'le',
]);

function createRng(seed?: number): () => number {
  let state = (seed === undefined ? (Date.now() ^ Math.floor(Math.random() * 0x100000000)) : seed) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalizeText(raw: string): string {
  return raw
    .replace(/\r\n?/g, '\n')
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/\u2013/g, '-')
    .replace(/\u2014/g, '--')
    .replace(/\u2026/g, '...')
    .replace(/\u00A0/g, ' ');
}

export function inspectText(raw: string) {
  const text = normalizeText(raw);
  let count = 0;
  let line = 1;
  let column = 1;
  let unsupported = 0;
  const locations: string[] = [];
  for (const character of text) {
    count++;
    if (character === '\n') {
      line++;
      column = 1;
      continue;
    }
    if (!printable.test(character)) {
      unsupported++;
      if (locations.length < 6) {
        const code = character.codePointAt(0)!.toString(16).toUpperCase().padStart(4, '0');
        locations.push(`第 ${line} 段第 ${column} 个字符 U+${code}`);
      }
    }
    column++;
  }
  const issue = unsupported ? `有 ${unsupported} 个不支持的字符。${locations.join('、')}。` : '';
  return { text, count, paragraphs: count ? line : 0, issue };
}

type TextSegment =
  | { kind: 'literal'; text: string }
  | { kind: 'draft'; draftText: string; finalText: string };

function parseSegments(text: string, draftMarkup: boolean): TextSegment[] {
  if (!draftMarkup) return [{ kind: 'literal', text }];
  const segments: TextSegment[] = [];
  const pattern = /\[\[draft:([\s\S]*?)=>([\s\S]*?)\]\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ kind: 'literal', text: text.slice(lastIndex, match.index) });
    }
    const rawDraft = match[1] ?? '';
    const rawFinal = match[2] ?? '';
    if (rawDraft.includes('\n') || rawFinal.includes('\n')) {
      throw new Error('草稿标记内不允许跨段落换行。');
    }
    const draftText = rawDraft.trim();
    const finalText = rawFinal.trim();
    if (!draftText || !finalText) {
      throw new Error('草稿标记的草稿与终稿内容不能为空。');
    }
    segments.push({ kind: 'draft', draftText, finalText });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) {
    segments.push({ kind: 'literal', text: text.slice(lastIndex) });
  }
  return segments;
}

export function inspectDraftMarkup(text: string): { preview: string; draftCount: number; issue: string } {
  try {
    const segments = parseSegments(text, true);
    let draftCount = 0;
    const preview = segments
      .map((segment) => {
        if (segment.kind === 'draft') {
          draftCount++;
          return segment.finalText;
        }
        return segment.text;
      })
      .join('');
    return { preview, draftCount, issue: '' };
  } catch (error) {
    return {
      preview: text,
      draftCount: 0,
      issue: error instanceof Error ? error.message : '草稿标记格式无效。',
    };
  }
}

interface WordToken {
  readonly stem: string;
  readonly punct: string;
}

function parseEligibleWord(token: string | undefined): WordToken | null {
  if (!token || /["'\-()./]|http/i.test(token)) return null;
  const match = /^([a-zA-Z]{3,})([,;:]?)$/.exec(token);
  return match ? { stem: match[1]!, punct: match[2]! } : null;
}

function applyCase(template: string, replacementLower: string): string {
  return template >= 'A' && template <= 'Z' ? replacementLower.toUpperCase() : replacementLower;
}

function pushCharacter(
  actions: Action[],
  character: string,
  ikiMs: number,
  source: ActionSource,
  isFirstAction: () => boolean,
): void {
  actions.push({
    kind: 'character',
    character,
    ikiMs: isFirstAction() ? 280 : ikiMs,
    dwellMs: DEFAULT_DWELL_MS,
    source,
  });
}

function pushBackspaces(actions: Action[], count: number, firstIkiMs: number, cognitive: boolean): void {
  for (let i = 0; i < count; i++) {
    actions.push({
      kind: 'backspace',
      ikiMs: i === 0 ? firstIkiMs : 115,
      dwellMs: 50,
      source: cognitive ? 'draft-backspace' : 'typo-correction',
      ...(cognitive && i === 0 ? { pauseHint: 'cognitive' as const } : {}),
    });
  }
}

function emitContextualSkipAhead(
  actions: Action[],
  rawWord1: string,
  w1: WordToken,
  w2: WordToken,
  w3: WordToken | null,
  rng: () => number,
  isFirstAction: () => boolean,
): void {
  let falseStart = applyCase(w1.stem[0]!, w2.stem[0]!.toLowerCase()) + w2.stem.slice(1);
  if (w3 && falseStart.length <= 8 && rng() < 0.45) {
    const maxAdd = Math.min(w3.stem.length, 14 - falseStart.length - 1);
    if (maxAdd >= 2) {
      const addLen = Math.min(maxAdd, 2 + Math.floor(rng() * (maxAdd - 1)));
      falseStart += ' ' + w3.stem.slice(0, addLen);
    }
  } else if (falseStart.length >= 6 && rng() < 0.30) {
    falseStart = falseStart.slice(0, 4 + Math.floor(rng() * (falseStart.length - 4)));
  }
  for (const ch of falseStart) {
    pushCharacter(actions, ch, 155, 'draft', isFirstAction);
  }
  pushBackspaces(actions, falseStart.length, 880, true);
  for (let i = 0; i < rawWord1.length; i++) {
    pushCharacter(actions, rawWord1[i]!, i === 0 ? 280 : 155, i === 0 ? 'draft-revision' : 'normal', isFirstAction);
  }
}

function emitWordRestart(
  actions: Action[],
  rawWord: string,
  stem: string,
  rng: () => number,
  isFirstAction: () => boolean,
): void {
  const len = Math.min(stem.length, 4 + Math.floor(rng() * 6));
  for (let i = 0; i < len - 1; i++) {
    pushCharacter(actions, stem[i]!, 155, 'draft', isFirstAction);
  }
  const lastChar = stem[len - 1]!;
  const neighbors = QWERTY_NEIGHBORS[lastChar.toLowerCase()];
  const finalChar = neighbors && neighbors.length > 0 && rng() < 0.5
    ? applyCase(lastChar, neighbors[Math.floor(rng() * neighbors.length)]!)
    : lastChar;
  pushCharacter(actions, finalChar, 155, 'draft', isFirstAction);
  pushBackspaces(actions, len, 760, true);
  for (let i = 0; i < rawWord.length; i++) {
    pushCharacter(actions, rawWord[i]!, i === 0 ? 260 : 155, i === 0 ? 'draft-revision' : 'normal', isFirstAction);
  }
}

function tryEmitCrossWordTypo(
  actions: Action[],
  w1: WordToken,
  w2: WordToken,
  rawWord2: string,
  tokenCol: number,
  rng: () => number,
  isFirstAction: () => boolean,
): boolean {
  if (w1.stem.length < 4 || w2.stem.length < 3) return false;
  const minIdx = Math.max(1, w1.stem.length - 6);
  const typoIdx = minIdx + Math.floor(rng() * (w1.stem.length - minIdx));
  if (tokenCol + typoIdx < 3) return false;
  const targetChar = w1.stem[typoIdx]!;
  const neighbors = QWERTY_NEIGHBORS[targetChar.toLowerCase()];
  if (!neighbors || neighbors.length === 0) return false;
  const overshoot = Math.min(w2.stem.length, 2 + Math.floor(rng() * 3));
  const tailLen = (w1.stem.length - typoIdx) + 1 + overshoot;
  if (tailLen > 14) return false;

  for (let i = 0; i < typoIdx; i++) {
    pushCharacter(actions, w1.stem[i]!, 155, 'normal', isFirstAction);
  }
  const wrongLower = neighbors[Math.floor(rng() * neighbors.length)]!;
  pushCharacter(actions, applyCase(targetChar, wrongLower), 155, 'typo', isFirstAction);
  for (let i = typoIdx + 1; i < w1.stem.length; i++) {
    pushCharacter(actions, w1.stem[i]!, 155, 'typo', isFirstAction);
  }
  pushCharacter(actions, ' ', 155, 'draft', isFirstAction);
  for (let i = 0; i < overshoot; i++) {
    pushCharacter(actions, w2.stem[i]!, 155, 'draft', isFirstAction);
  }
  pushBackspaces(actions, tailLen, 780, true);
  for (let i = typoIdx; i < w1.stem.length; i++) {
    pushCharacter(actions, w1.stem[i]!, i === typoIdx ? 240 : 155, i === typoIdx ? 'draft-revision' : 'typo-correction', isFirstAction);
  }
  pushCharacter(actions, ' ', 155, 'normal', isFirstAction);
  for (const ch of rawWord2) {
    pushCharacter(actions, ch, 155, 'normal', isFirstAction);
  }
  return true;
}

function appendWordWithPossibleTypo(
  actions: Action[],
  rawWord: string,
  w1: WordToken | null,
  tokenCol: number,
  typoRate: number,
  rng: () => number,
  isFirstAction: () => boolean,
): void {
  const pushChar = (character: string, ikiMs: number, source: ActionSource) => {
    pushCharacter(actions, character, ikiMs, source, isFirstAction);
  };

  if (!w1 || typoRate <= 0) {
    for (const character of rawWord) pushChar(character, 155, 'normal');
    return;
  }

  const stem = w1.stem;
  let typoIndex = -1;
  for (let i = 0; i < stem.length; i++) {
    // Google Docs Auto-list exclusion zone: never inject typos in the first 3 columns of a line.
    if (tokenCol + i < 3) continue;
    if (rng() < typoRate) {
      typoIndex = i;
      break;
    }
  }

  if (typoIndex === -1) {
    for (const character of rawWord) pushChar(character, 155, 'normal');
    return;
  }

  const targetChar = stem[typoIndex]!;
  const nextChar = stem[typoIndex + 1];
  const canTranspose = nextChar !== undefined && targetChar.toLowerCase() !== nextChar.toLowerCase();
  const pair = canTranspose ? (targetChar + nextChar).toLowerCase() : '';
  const crossHand = canTranspose && (LEFT_HAND_LETTERS.has(targetChar.toLowerCase()) !== LEFT_HAND_LETTERS.has(nextChar.toLowerCase()));
  const transpositionChance = TRANSPOSITION_BIGRAMS.has(pair) || crossHand ? 0.40 : 0.18;
  const roll = rng();

  for (let i = 0; i < typoIndex; i++) {
    pushChar(stem[i]!, 155, 'normal');
  }

  if (canTranspose && roll < transpositionChance) {
    pushChar(nextChar!, 155, 'typo');
    pushChar(targetChar, 155, 'typo');
    const maxLag = Math.min(2, stem.length - (typoIndex + 2));
    const lag = maxLag > 0 && rng() < 0.45 ? 1 + (maxLag >= 2 && rng() < 0.35 ? 1 : 0) : 0;
    for (let j = 0; j < lag; j++) {
      pushChar(stem[typoIndex + 2 + j]!, 155, 'typo');
    }
    const bsCount = 2 + lag;
    pushBackspaces(actions, bsCount, 380, false);
    for (let j = 0; j < bsCount; j++) {
      pushChar(stem[typoIndex + j]!, j === 0 ? 190 : 155, 'typo-correction');
    }
    for (let i = typoIndex + bsCount; i < stem.length; i++) {
      pushChar(stem[i]!, 155, 'normal');
    }
  } else if (roll < transpositionChance + 0.16 && stem.length - typoIndex >= 2) {
    const maxLag = Math.min(2, stem.length - (typoIndex + 1));
    const lag = maxLag >= 2 && rng() < 0.4 ? 2 : 1;
    for (let j = 0; j < lag; j++) {
      pushChar(stem[typoIndex + 1 + j]!, 155, 'typo');
    }
    pushBackspaces(actions, lag, 380, false);
    for (let i = typoIndex; i < stem.length; i++) {
      pushChar(stem[i]!, i === typoIndex ? 190 : 155, i < typoIndex + 1 + lag ? 'typo-correction' : 'normal');
    }
  } else if (roll < transpositionChance + 0.30) {
    pushChar(targetChar, 155, 'typo');
    pushChar(targetChar, 155, 'typo');
    const maxLag = Math.min(2, stem.length - (typoIndex + 1));
    const lag = maxLag > 0 && rng() < 0.45 ? 1 + (maxLag >= 2 && rng() < 0.3 ? 1 : 0) : 0;
    for (let j = 0; j < lag; j++) {
      pushChar(stem[typoIndex + 1 + j]!, 155, 'typo');
    }
    pushBackspaces(actions, 1 + lag, 360, false);
    for (let j = 0; j < lag; j++) {
      pushChar(stem[typoIndex + 1 + j]!, j === 0 ? 185 : 155, 'typo-correction');
    }
    for (let i = typoIndex + 1 + lag; i < stem.length; i++) {
      pushChar(stem[i]!, 155, 'normal');
    }
  } else {
    const neighbors = QWERTY_NEIGHBORS[targetChar.toLowerCase()];
    if (!neighbors || neighbors.length === 0) {
      for (let i = typoIndex; i < stem.length; i++) pushChar(stem[i]!, 155, 'normal');
    } else {
      const wrongLower = neighbors[Math.floor(rng() * neighbors.length)]!;
      pushChar(applyCase(targetChar, wrongLower), 155, 'typo');
      const maxLag = Math.min(3, stem.length - (typoIndex + 1));
      let lag = 0;
      if (maxLag >= 1) {
        const lagRoll = rng();
        if (maxLag >= 3 && lagRoll >= 0.88) lag = 3;
        else if (maxLag >= 2 && lagRoll >= 0.68) lag = 2;
        else if (lagRoll >= 0.38) lag = 1;
      }
      for (let j = 0; j < lag; j++) {
        pushChar(stem[typoIndex + 1 + j]!, 155, 'typo');
      }
      const bsCount = 1 + lag;
      pushBackspaces(actions, bsCount, 380, false);
      for (let j = 0; j < bsCount; j++) {
        pushChar(stem[typoIndex + j]!, j === 0 ? 190 : 155, 'typo-correction');
      }
      for (let i = typoIndex + bsCount; i < stem.length; i++) {
        pushChar(stem[i]!, 155, 'normal');
      }
    }
  }

  for (const ch of w1.punct) {
    pushChar(ch, 155, 'normal');
  }
}

export function verifyFinalConservation(
  plan: TaskPlan,
  anchor?: Pick<Anchor, 'left' | 'right'>,
): void {
  const finalInserted = plan.steps.at(-1)?.after;
  const left = anchor?.left ?? '';
  const right = anchor?.right ?? '';
  if (finalInserted === undefined || left + finalInserted + right !== left + plan.text + right) {
    throw new Error('Trajectory final text conservation violated');
  }
}

export function compileText(raw: string, options?: boolean | TrajectoryOptions): TaskPlan {
  const opts: TrajectoryOptions = typeof options === 'boolean' ? { fixture: options } : (options ?? {});
  const fixture = opts.fixture === true;
  const linear = opts.linear === true;
  const draftMarkup = !linear && opts.draftMarkup === true;

  let preset: RevisionPreset;
  if (linear) {
    preset = REVISION_PRESETS.none;
  } else if (opts.revisionLevel !== undefined) {
    const base = REVISION_PRESETS[opts.revisionLevel] ?? REVISION_PRESETS.normal;
    preset = opts.typoRate !== undefined
      ? { ...base, typoRate: Math.max(0, Math.min(1, opts.typoRate)) }
      : base;
  } else if (opts.typoRate !== undefined) {
    preset = {
      typoRate: Math.max(0, Math.min(1, opts.typoRate)),
      skipAheadProb: 0,
      wordRestartProb: 0,
      crossWordProb: 0,
    };
  } else {
    preset = REVISION_PRESETS.normal;
  }

  const { text, issue } = inspectText(raw);
  if (issue) throw new Error(issue);
  if (!text) throw new Error('请先输入要写入的纯文本。');
  if (fixture) {
    if (text !== EXPECTED) throw new Error('39 键回归样本已改变。请重新选择夹具或按自定义文本检查。');
    const plan: TaskPlan = { text, fixture, steps: PLAN };
    verifyFinalConservation(plan);
    return plan;
  }

  const segments = parseSegments(text, draftMarkup);
  const cleanRawText = segments.map((segment) => (segment.kind === 'literal' ? segment.text : segment.finalText)).join('');
  if (!cleanRawText) throw new Error('请先输入要写入的纯文本。');

  const rng = createRng(opts.seed);
  const actions: Action[] = [];
  const isFirstAction = () => actions.length === 0;
  let lineCol = 0;

  for (const segment of segments) {
    if (segment.kind === 'draft') {
      for (const character of segment.draftText) {
        actions.push({
          kind: 'character',
          character,
          ikiMs: isFirstAction() ? 280 : 155,
          dwellMs: DEFAULT_DWELL_MS,
          source: 'draft',
        });
      }
      for (let i = 0; i < segment.draftText.length; i++) {
        actions.push({
          kind: 'backspace',
          ikiMs: i === 0 ? 950 : 120,
          dwellMs: 50,
          source: 'draft-backspace',
          ...(i === 0 ? { pauseHint: 'cognitive' as const } : {}),
        });
      }
      for (let i = 0; i < segment.finalText.length; i++) {
        actions.push({
          kind: 'character',
          character: segment.finalText[i]!,
          ikiMs: i === 0 ? 320 : 155,
          dwellMs: DEFAULT_DWELL_MS,
          source: 'draft-revision',
        });
      }
      lineCol += segment.finalText.length;
      continue;
    }

    const lines = segment.text.split('\n');
    for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
      if (lineIdx > 0) {
        actions.push({
          kind: 'enter',
          ikiMs: isFirstAction() ? 280 : 220,
          dwellMs: DEFAULT_DWELL_MS,
          source: 'normal',
        });
        lineCol = 0;
      }
      const line = lines[lineIdx]!;
      const tokens = line.match(/ +|[^ ]+/g) ?? [];
      for (let ti = 0; ti < tokens.length; ti++) {
        const token = tokens[ti]!;
        if (token[0] === ' ') {
          for (const space of token) {
            pushCharacter(actions, space, 155, 'normal', isFirstAction);
          }
          lineCol += token.length;
          continue;
        }

        const w1 = parseEligibleWord(token);
        const w2 = tokens[ti + 1] === ' ' ? parseEligibleWord(tokens[ti + 2]) : null;
        const w3 = w2 && !w2.punct && tokens[ti + 3] === ' ' ? parseEligibleWord(tokens[ti + 4]) : null;

        if (
          w1 && w2 && !w1.punct && lineCol >= 3 &&
          w1.stem.toLowerCase() !== w2.stem.toLowerCase() &&
          w2.stem.length >= 3 && w2.stem.length <= 12 &&
          rng() < preset.skipAheadProb
        ) {
          emitContextualSkipAhead(actions, token, w1, w2, w3, rng, isFirstAction);
          lineCol += token.length;
          continue;
        }

        if (
          w1 && w2 && !w1.punct && lineCol >= 3 &&
          rng() < preset.crossWordProb &&
          tryEmitCrossWordTypo(actions, w1, w2, tokens[ti + 2]!, lineCol, rng, isFirstAction)
        ) {
          lineCol += token.length + 1 + tokens[ti + 2]!.length;
          ti += 2;
          continue;
        }

        if (w1 && lineCol >= 3 && w1.stem.length >= 5 && rng() < preset.wordRestartProb) {
          emitWordRestart(actions, token, w1.stem, rng, isFirstAction);
          lineCol += token.length;
          continue;
        }

        appendWordWithPossibleTypo(actions, token, w1, lineCol, preset.typoRate, rng, isFirstAction);
        lineCol += token.length;
      }
    }
  }

  const plan: TaskPlan = { text: cleanRawText, fixture: false, steps: compilePlan(actions, cleanRawText) };
  verifyFinalConservation(plan);
  return plan;
}

export const EXPECTED = 'Test\nThe plan is clear.';

const characters = (text: string, initialIki = 155): Action[] => Array.from(text, (character, index) => ({
  kind: 'character', character, ikiMs: index === 0 ? initialIki : 155, dwellMs: DEFAULT_DWELL_MS,
}));

export function compilePlan(actions: readonly Action[], expected: string): Step[] {
  let inserted = '';
  const steps = actions.map((action): Step => {
    const before = inserted;
    if (!Number.isFinite(action.ikiMs) || action.ikiMs < 1 || !Number.isFinite(action.dwellMs) || action.dwellMs < 1) {
      throw new Error('Invalid key timing');
    }
    if (action.kind === 'backspace') {
      if (!inserted || inserted.endsWith('\n')) throw new Error('Backspace crosses the insertion or line boundary');
      inserted = inserted.slice(0, -1);
    } else if (action.kind === 'enter') {
      inserted += '\n';
    } else if (action.kind === 'character' && printable.test(action.character)) {
      inserted += action.character;
    } else {
      throw new Error('Unsupported key');
    }
    return { ...action, before, after: inserted };
  });
  if (inserted !== expected || steps.length === 0) throw new Error('Unexpected final text');
  return steps;
}

const prefix = 'The pla';
export const PLAN = compilePlan([
  ...characters('Tesr', 280),
  { kind: 'backspace', ikiMs: 410, dwellMs: 50 },
  ...characters('t'),
  { kind: 'enter', ikiMs: 360, dwellMs: DEFAULT_DWELL_MS },
  ...characters(prefix, 480),
  ...Array.from({ length: prefix.length }, (_, index): Action => ({
    kind: 'backspace',
    ikiMs: index === 0 ? 1100 : 145,
    dwellMs: 50,
    ...(index === 0 ? { pauseHint: 'cognitive' as const } : {}),
  })),
  ...characters('The plan is clear.', 420),
], EXPECTED);

export interface BodySnapshot {
  text: string;
  caret: number;
  editorNode: number;
  canvasPosition?: string;
  brailleParagraphs?: boolean;
}

export interface Anchor {
  left: string;
  right: string;
  editorNode: number;
  canvasPosition?: string;
  brailleParagraphs?: boolean;
}

export function anchorAt(snapshot: BodySnapshot): Anchor {
  if (!Number.isInteger(snapshot.caret) || snapshot.caret < 0 || snapshot.caret > snapshot.text.length) {
    throw new Error('Invalid insertion point');
  }
  // Native ranges use UTF-16 offsets. Avoid splitting a surrogate pair on insertion.
  if (/[\uD800-\uDBFF]$/.test(snapshot.text.slice(0, snapshot.caret)) &&
      /^[\uDC00-\uDFFF]/.test(snapshot.text.slice(snapshot.caret))) {
    throw new Error('Insertion point splits a character');
  }
  return {
    left: snapshot.text.slice(0, snapshot.caret),
    right: snapshot.text.slice(snapshot.caret),
    editorNode: snapshot.editorNode,
    canvasPosition: snapshot.canvasPosition,
    brailleParagraphs: snapshot.brailleParagraphs,
  };
}

export interface ReadWindow {
  start: number;
  end: number;
}

function isSpaceOrNbsp(character: string | undefined): boolean {
  return character === ' ' || character === '\u00a0';
}

export function brailleBoundarySpaces(expected: string, insertedFrom: number, insertedTo: number) {
  let leftWsStart = insertedFrom;
  while (leftWsStart > 0 && isSpaceOrNbsp(expected[leftWsStart - 1])) {
    leftWsStart--;
  }
  let rightWsEnd = insertedTo;
  while (rightWsEnd < expected.length && isSpaceOrNbsp(expected[rightWsEnd])) {
    rightWsEnd++;
  }
  return { leftWsStart, rightWsEnd };
}

function isBrailleSpace(observed: string | undefined, expected: string, at: number) {
  const boundary = (character: string | undefined) =>
    character === undefined || character === '\n' || character === ' ' || character === '\u00a0';
  return isSpaceOrNbsp(observed) && isSpaceOrNbsp(expected[at]) &&
    (boundary(expected[at - 1]) || boundary(expected[at + 1]));
}

export function isSmartQuoteMatch(observed: string | undefined, expectedChar: string | undefined): boolean {
  if (expectedChar === '"') return observed === '"' || observed === '\u201c' || observed === '\u201d';
  if (expectedChar === "'") return observed === "'" || observed === '\u2018' || observed === '\u2019';
  return false;
}

export function isEquivalentBrailleChar(
  observed: string | undefined,
  expected: string,
  at: number,
  insertedFrom: number,
  insertedTo: number,
  braille: boolean,
  leftWsStart?: number,
  rightWsEnd?: number,
): boolean {
  if (observed === expected[at]) return true;
  if (!braille) return false;
  if (at >= insertedFrom && at < insertedTo) {
    return isBrailleSpace(observed, expected, at) || isSmartQuoteMatch(observed, expected[at]);
  }
  const bounds = leftWsStart !== undefined && rightWsEnd !== undefined
    ? { leftWsStart, rightWsEnd }
    : brailleBoundarySpaces(expected, insertedFrom, insertedTo);
  if ((at >= bounds.leftWsStart && at < insertedFrom) || (at >= insertedTo && at < bounds.rightWsEnd)) {
    return isSpaceOrNbsp(observed) && isSpaceOrNbsp(expected[at]);
  }
  return false;
}

function matchesRange(
  observed: string,
  expected: string,
  from: number,
  insertedFrom: number,
  insertedTo: number,
  braille: boolean,
  leftWsStart?: number,
  rightWsEnd?: number,
) {
  if (observed === expected.slice(from, from + observed.length)) return true;
  if (!braille) return false;
  const bounds = leftWsStart !== undefined && rightWsEnd !== undefined
    ? { leftWsStart, rightWsEnd }
    : brailleBoundarySpaces(expected, insertedFrom, insertedTo);
  for (let i = 0; i < observed.length; i++) {
    const at = from + i;
    // The verified Docs Braille mirror encodes leading, trailing and repeated ASCII spaces with NBSP,
    // may convert straight ASCII quotes inside inserted text into typographic smart quotes,
    // and may normalize whitespace directly adjacent to the insertion point in both directions.
    if (!isEquivalentBrailleChar(observed[i], expected, at, insertedFrom, insertedTo, true, bounds.leftWsStart, bounds.rightWsEnd)) {
      return false;
    }
  }
  return true;
}

function normalizeBrailleOverlap(text: string): string {
  return text.replace(/\u00a0/g, ' ').replace(/[\u201c\u201d]/g, '"').replace(/[\u2018\u2019]/g, "'");
}

function hasUniqueBrailleOverlap(normalizedText: string, overlap: string): boolean {
  if (overlap.length < 16) return false;
  // An equivalent occurrence elsewhere could also be the source of a cropped read.
  const normalizedOverlap = normalizeBrailleOverlap(overlap);
  const first = normalizedText.indexOf(normalizedOverlap);
  return first >= 0 && normalizedText.indexOf(normalizedOverlap, first + 1) === -1;
}

export function batchLowWatermark(anchor: Anchor, beforeInserted: string, steps: readonly Step[]): number {
  let minLength = beforeInserted.length;
  for (const step of steps) {
    if (step.before.length < minLength) minLength = step.before.length;
    if (step.after.length < minLength) minLength = step.after.length;
  }
  return anchor.left.length + minLength;
}

export function sameTextPosition(before: string, after: string): boolean {
  if (before.length !== after.length) return false;
  const beforeLines = before.split('\n');
  const afterLines = after.split('\n');
  return beforeLines.length === afterLines.length && beforeLines.at(-1)?.length === afterLines.at(-1)?.length;
}

export function parseCanvasPosition(position: string | undefined): { page: number; x: number; y: number } | undefined {
  if (!position) return undefined;
  const match = /^(\d+):(-?\d+):(-?\d+)$/.exec(position);
  if (!match) return undefined;
  return { page: Number(match[1]), x: Number(match[2]), y: Number(match[3]) };
}

export function sameCanvasPosition(first: string | undefined, second: string | undefined, tolerancePx = 2): boolean {
  if (first === second) return true;
  const a = parseCanvasPosition(first);
  const b = parseCanvasPosition(second);
  if (!a || !b) return false;
  return a.page === b.page && Math.abs(a.x - b.x) <= tolerancePx && Math.abs(a.y - b.y) <= tolerancePx;
}

export interface BreakpointMatch {
  skipChars: number;
  remainingChars: number;
  totalFinalChars: number;
  alreadyComplete: boolean;
  matchedCheckpoint: boolean;
  matchMode: 'exact' | 'aligned' | 'tail';
  inexactChars?: number;
  cursorInMiddle?: boolean;
  remainderAlreadyPresent?: boolean;
  beforeTail: string;
  afterHead: string;
}

function canonicalizeBreakpointDoc(docText: string): string {
  return normalizeText(docText);
}

function countNonWs(text: string): number {
  let count = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code !== 32 && code !== 10 && code !== 13 && code !== 9 && code !== 160) count++;
  }
  return count;
}

function isWhitespaceCode(code: number): boolean {
  return code === 32 || code === 10 || code === 13 || code === 9 || code === 160;
}

const KGRAM_SIZE = 8;
const KGRAM_MAX_OCC = 8;

function hashKgram(text: string, start: number): number {
  let h1 = 2166136261;
  let h2 = 5381;
  for (let j = 0; j < KGRAM_SIZE; j++) {
    const code = text.charCodeAt(start + j);
    h1 = Math.imul(h1 ^ code, 16777619) >>> 0;
    h2 = (Math.imul(h2, 33) ^ code) >>> 0;
  }
  return (h1 & 0x1fffff) * 4294967296 + h2;
}

function equalKgram(a: string, aStart: number, b: string, bStart: number): boolean {
  for (let j = 0; j < KGRAM_SIZE; j++) {
    if (a.charCodeAt(aStart + j) !== b.charCodeAt(bStart + j)) return false;
  }
  return true;
}

function buildKgramIndex(text: string): Map<number, number[] | null> {
  const index = new Map<number, number[] | null>();
  if (text.length < KGRAM_SIZE) return index;
  let wsInWindow = 0;
  for (let i = 0; i < KGRAM_SIZE; i++) {
    if (isWhitespaceCode(text.charCodeAt(i))) wsInWindow++;
  }
  for (let i = 0; i <= text.length - KGRAM_SIZE; i++) {
    if (i > 0) {
      if (isWhitespaceCode(text.charCodeAt(i - 1))) wsInWindow--;
      if (isWhitespaceCode(text.charCodeAt(i + KGRAM_SIZE - 1))) wsInWindow++;
    }
    if (KGRAM_SIZE - wsInWindow < 4) continue;
    const h = hashKgram(text, i);
    const existing = index.get(h);
    if (existing === null) continue;
    if (existing === undefined) {
      index.set(h, [i]);
    } else if (existing.length >= KGRAM_MAX_OCC) {
      index.set(h, null);
    } else {
      existing.push(i);
    }
  }
  return index;
}

function longestCommonSuffixLength(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(a.length - 1 - i) === b.charCodeAt(b.length - 1 - i)) i++;
  return i;
}

function buildBreakpointMatch(
  finalText: string,
  skipChars: number,
  matchedCheckpoint: boolean,
  matchMode: BreakpointMatch['matchMode'],
  inexactChars?: number,
): BreakpointMatch {
  const remainingChars = finalText.length - skipChars;
  const beforeTail = finalText.slice(Math.max(0, skipChars - 24), skipChars);
  const afterHead = finalText.slice(skipChars, skipChars + 24);
  return {
    skipChars,
    remainingChars,
    totalFinalChars: finalText.length,
    alreadyComplete: remainingChars === 0,
    matchedCheckpoint,
    matchMode,
    ...(inexactChars !== undefined && inexactChars > 0 ? { inexactChars } : {}),
    beforeTail,
    afterHead,
  };
}

type L1MatchResult =
  | { kind: 'exact'; skipChars: number; matchedCheckpoint: boolean; suffixOnly: boolean }
  | { kind: 'weak_checkpoint'; skipChars: number; matchedCheckpoint: boolean }
  | { kind: 'ambiguous' }
  | { kind: 'none' };

function matchBreakpointL1(
  doc: string,
  finalText: string,
  sameDocCp: boolean,
  cpLen: number,
  allowInteriorMatch: boolean,
  lps: Int32Array,
  nonWsPrefix: Int32Array,
): L1MatchResult {
  const m = finalText.length;
  // Case A (cropped / full internal match): check whether ALL of doc appears contiguously inside finalText.
  if (doc.length >= 24 && doc.length <= m && countNonWs(doc) >= 16) {
    const firstPos = finalText.indexOf(doc);
    if (firstPos !== -1) {
      const secondPos = finalText.indexOf(doc, firstPos + 1);
      if (secondPos === -1) {
        if (firstPos === 0 || allowInteriorMatch) {
          const endOffset = firstPos + doc.length;
          return { kind: 'exact', skipChars: endOffset, matchedCheckpoint: sameDocCp && endOffset === cpLen, suffixOnly: false };
        }
      } else {
        if (!sameDocCp) return { kind: 'ambiguous' };
        if (cpLen >= doc.length && finalText.startsWith(doc, cpLen - doc.length)) {
          return { kind: 'exact', skipChars: cpLen, matchedCheckpoint: true, suffixOnly: false };
        }
        const afterCp = finalText.indexOf(doc, Math.max(0, cpLen - doc.length + 1));
        if (afterCp !== -1 && finalText.indexOf(doc, afterCp + 1) === -1) {
          return { kind: 'exact', skipChars: afterCp + doc.length, matchedCheckpoint: false, suffixOnly: false };
        }
        return { kind: 'ambiguous' };
      }
    }
  }

  // Case B (linear-time KMP): longest suffix of doc matching a prefix of finalText.
  const q = matchingSuffixLength(doc, finalText, lps);
  let weakCandidate: L1MatchResult | null = null;
  for (let k = q; k > 0; k = lps[k - 1]!) {
    const boundaryOk = k >= 24 || doc.length === k || !/[a-zA-Z0-9]/.test(doc[doc.length - k - 1]!);
    const cpBoundaryOk = k >= 16 || doc.length === k || !/[a-zA-Z0-9]/.test(doc[doc.length - k - 1]!);
    const checkpointEligible = sameDocCp && k >= 4 && (k >= cpLen || cpBoundaryOk);
    const fullShortDraft = k === m && k >= 8;
    const longOverlap = k >= 16 && nonWsPrefix[k]! >= 8 && boundaryOk;
    if (fullShortDraft || longOverlap) {
      return { kind: 'exact', skipChars: k, matchedCheckpoint: sameDocCp && k >= cpLen, suffixOnly: k < doc.length };
    }
    if (checkpointEligible && !weakCandidate) {
      weakCandidate = { kind: 'weak_checkpoint', skipChars: k, matchedCheckpoint: sameDocCp && k >= cpLen };
    }
  }
  return weakCandidate ?? { kind: 'none' };
}

interface AnchorRun {
  rStart: number;
  fStart: number;
  len: number;
  delta: number;
}

function alignMonotonicRuns(
  region: string,
  target: string,
  index: Map<number, number[] | null>,
): AnchorRun[] {
  const runs: AnchorRun[] = [];
  if (region.length < KGRAM_SIZE || target.length < KGRAM_SIZE) return runs;
  let active: AnchorRun[] = [];
  let wsInWindow = 0;
  for (let i = 0; i < KGRAM_SIZE; i++) {
    if (isWhitespaceCode(region.charCodeAt(i))) wsInWindow++;
  }
  for (let rPos = 0; rPos <= region.length - KGRAM_SIZE; rPos++) {
    if (rPos > 0) {
      if (isWhitespaceCode(region.charCodeAt(rPos - 1))) wsInWindow--;
      if (isWhitespaceCode(region.charCodeAt(rPos + KGRAM_SIZE - 1))) wsInWindow++;
    }
    if (KGRAM_SIZE - wsInWindow < 4) {
      active = [];
      continue;
    }
    const positions = index.get(hashKgram(region, rPos));
    if (!positions) {
      active = [];
      continue;
    }
    const nextActive: AnchorRun[] = [];
    for (const fPos of positions) {
      if (!equalKgram(region, rPos, target, fPos)) continue;
      const delta = fPos - rPos;
      let extended: AnchorRun | undefined;
      for (const prev of active) {
        if (prev.delta === delta && prev.rStart + prev.len - KGRAM_SIZE === rPos - 1) {
          prev.len++;
          extended = prev;
          break;
        }
      }
      if (extended) {
        nextActive.push(extended);
      } else {
        const created: AnchorRun = { rStart: rPos, fStart: fPos, len: KGRAM_SIZE, delta };
        runs.push(created);
        nextActive.push(created);
      }
    }
    active = nextActive;
  }
  return runs;
}

function isWordBoundaryChar(ch: string | undefined): boolean {
  return ch === undefined || !/[a-zA-Z0-9]/.test(ch);
}

interface BreakpointAlignment {
  startOffset: number;
  skipChars: number;
  inexactChars: number;
  matchedChars: number;
  startsAtDraftOpening: boolean;
}

function isBetterAlignment(candidate: BreakpointAlignment, current: BreakpointAlignment): boolean {
  return candidate.matchedChars > current.matchedChars ||
    (candidate.matchedChars === current.matchedChars && candidate.inexactChars < current.inexactChars);
}

function matchBreakpointL2(
  doc: string,
  finalText: string,
  index: Map<number, number[] | null>,
  trimSpaces: number,
  sameDocCp: boolean,
  cpLen: number,
): BreakpointAlignment | 'ambiguous' | null {
  if (doc.length < 20 || countNonWs(doc) < 16 || finalText.length < 20) return null;

  // Positive shifts suggest a heading before the draft. Always consider the full read as well.
  const originVotes = new Map<number, { origin: number; votes: number }>();
  let wsInWindow = 0;
  for (let i = 0; i < KGRAM_SIZE; i++) {
    if (isWhitespaceCode(doc.charCodeAt(i))) wsInWindow++;
  }
  for (let dPos = 0; dPos <= doc.length - KGRAM_SIZE; dPos++) {
    if (dPos > 0) {
      if (isWhitespaceCode(doc.charCodeAt(dPos - 1))) wsInWindow--;
      if (isWhitespaceCode(doc.charCodeAt(dPos + KGRAM_SIZE - 1))) wsInWindow++;
    }
    if (KGRAM_SIZE - wsInWindow < 4) continue;
    const positions = index.get(hashKgram(doc, dPos));
    if (!positions) continue;
    for (const fPos of positions) {
      if (fPos >= dPos) continue;
      if (!equalKgram(doc, dPos, finalText, fPos)) continue;
      const impliedOrigin = dPos - fPos;
      const bucket = Math.floor(impliedOrigin / 8);
      const entry = originVotes.get(bucket);
      if (entry) {
        entry.votes++;
        if (impliedOrigin < entry.origin) entry.origin = impliedOrigin;
      } else {
        originVotes.set(bucket, { origin: impliedOrigin, votes: 1 });
      }
    }
  }

  const candidateOrigins = [0];
  for (let i = 0; i < 4 && originVotes.size > 0; i++) {
    let best: { origin: number; votes: number } | undefined;
    for (const entry of originVotes.values()) {
      if (!best || entry.votes > best.votes || (entry.votes === best.votes && entry.origin < best.origin)) best = entry;
    }
    if (!best) break;
    candidateOrigins.push(best.origin);
    originVotes.delete(Math.floor(best.origin / 8));
  }

  let bestAlignment: BreakpointAlignment | undefined;
  let occurrences: BreakpointAlignment[] = [];
  for (const docOrigin of candidateOrigins) {
    const region = docOrigin === 0 ? doc : doc.slice(docOrigin);
    const R = region.length;
    if (R < 16 || countNonWs(region) < 16) continue;
    const runs = alignMonotonicRuns(region, finalText, index);
    if (runs.length === 0) continue;

    const n = runs.length;
    const bestScore = new Float64Array(n);
    const parent = new Int32Array(n).fill(-1);
    const clipArr = new Int32Array(n);
    const chainFirstR = new Int32Array(n);

    for (let i = 0; i < n; i++) {
      const curr = runs[i]!;
      bestScore[i] = curr.len;
      chainFirstR[i] = curr.rStart;
      const lookbackStart = Math.max(0, i - 32);
      for (let j = i - 1; j >= lookbackStart; j--) {
        const prev = runs[j]!;
        const prevREnd = prev.rStart + prev.len;
        const prevFEnd = prev.fStart + prev.len;
        const overlap = Math.max(0, prevREnd - curr.rStart, prevFEnd - curr.fStart);
        if (overlap > 4 || curr.len - overlap < 4) continue;
        if (Math.abs(curr.delta - prev.delta) > 128) continue;
        const rGap = Math.max(0, curr.rStart - prevREnd);
        const fGap = Math.max(0, curr.fStart - prevFEnd);
        const candidateScore = bestScore[j]! + (curr.len - overlap) - 0.15 * Math.abs(rGap - fGap);
        if (candidateScore > bestScore[i]!) {
          bestScore[i] = candidateScore;
          parent[i] = j;
          clipArr[i] = overlap;
          chainFirstR[i] = chainFirstR[j]!;
        }
      }
    }

    // Each ending k-gram has bounded occurrences, so only a bounded number of chains can reach the tail.
    const regionOccurrences: BreakpointAlignment[] = [];
    let regionBest: BreakpointAlignment | undefined;
    for (let endIdx = 0; endIdx < n; endIdx++) {
      const end = runs[endIdx]!;
      if (R - (end.rStart + end.len) > 24 || chainFirstR[endIdx]! > 32) continue;
      const chain: AnchorRun[] = [];
      for (let cur = endIdx; cur !== -1; cur = parent[cur]!) {
        const run = runs[cur]!;
        const overlap = clipArr[cur]!;
        chain.push({
          rStart: run.rStart + overlap,
          fStart: run.fStart + overlap,
          len: run.len - overlap,
          delta: run.delta,
        });
      }
      chain.reverse();

      const candidate = scoreBreakpointAlignment(region, finalText, chain, trimSpaces);
      if (!candidate) continue;
      const existing = regionOccurrences.findIndex((occurrence) =>
        occurrence.startOffset === candidate.startOffset || occurrence.skipChars === candidate.skipChars);
      if (existing === -1) {
        regionOccurrences.push(candidate);
      } else {
        const prior = regionOccurrences[existing]!;
        if (isBetterAlignment(candidate, prior) ||
            (sameDocCp && candidate.skipChars === cpLen && prior.skipChars !== cpLen &&
             Math.abs(candidate.matchedChars - prior.matchedChars) <= 2 &&
             Math.abs(candidate.inexactChars - prior.inexactChars) <= 2)) {
          regionOccurrences[existing] = candidate;
        }
      }
      if (!regionBest || isBetterAlignment(candidate, regionBest)) regionBest = candidate;
    }
    // Compare occurrences of the same observed passage, using the strongest heading adjustment.
    if (regionBest && (!bestAlignment || isBetterAlignment(regionBest, bestAlignment))) {
      bestAlignment = regionBest;
      occurrences = regionOccurrences;
    }
  }

  if (occurrences.length > 1) {
    const best = occurrences.reduce((current, candidate) => isBetterAlignment(candidate, current) ? candidate : current);
    occurrences = occurrences.filter((candidate) =>
      candidate.matchedChars >= best.matchedChars - 2 && candidate.inexactChars <= best.inexactChars + 2);
  }
  if (occurrences.length > 1) {
    if (!sameDocCp) return 'ambiguous';
    const atCheckpoint = occurrences.find((candidate) => candidate.skipChars === cpLen);
    if (atCheckpoint) return atCheckpoint;
    const afterCheckpoint = occurrences.filter((candidate) => candidate.skipChars > cpLen);
    return afterCheckpoint.length === 1 ? afterCheckpoint[0]! : 'ambiguous';
  }
  const candidate = occurrences[0];
  // Leave a lone internal occurrence for the cropped-tail checks.
  return candidate?.startsAtDraftOpening ? candidate : null;
}

function scoreBreakpointAlignment(
  region: string,
  finalText: string,
  chain: readonly AnchorRun[],
  trimSpaces: number,
): BreakpointAlignment | null {
  const R = region.length;
  const first = chain[0]!;
  const last = chain[chain.length - 1]!;
  const startOffset = Math.max(0, first.delta);
  let matchedChars = 0;
  let matchedNonWs = 0;
  const addSpan = (str: string) => {
    matchedChars += str.length;
    matchedNonWs += countNonWs(str);
  };

  // Extend before first run
  if (first.rStart > 0 && first.fStart > startOffset) {
    const leftBack = longestCommonSuffixLength(region.slice(0, first.rStart), finalText.slice(startOffset, first.fStart));
    if (leftBack > 0) addSpan(region.slice(first.rStart - leftBack, first.rStart));
    const remR = first.rStart - leftBack;
    const remF = first.fStart - leftBack;
    if (remR > 0 && remF > startOffset) {
      const prefixForward = longestCommonPrefixLength(region.slice(0, remR), finalText.slice(startOffset, remF));
      if (prefixForward > 0) addSpan(region.slice(0, prefixForward));
    }
  }

  for (let t = 0; t < chain.length; t++) {
    const run = chain[t]!;
    addSpan(region.slice(run.rStart, run.rStart + run.len));
    if (t + 1 < chain.length) {
      const next = chain[t + 1]!;
      const rGap = region.slice(run.rStart + run.len, next.rStart);
      const fGap = finalText.slice(run.fStart + run.len, next.fStart);
      if (rGap.length > 0 && fGap.length > 0) {
        const lcp = longestCommonPrefixLength(rGap, fGap);
        if (lcp > 0) addSpan(rGap.slice(0, lcp));
        const lcs = longestCommonSuffixLength(rGap.slice(lcp), fGap.slice(lcp));
        if (lcs > 0) addSpan(rGap.slice(rGap.length - lcs));
      }
    }
  }

  const lastREnd = last.rStart + last.len;
  const lastFEnd = last.fStart + last.len;
  const rTail = region.slice(lastREnd);
  let endOffset = -1;
  let tailOk = false;

  if (rTail.length === 0) {
    const tailSpan = region.slice(last.rStart, lastREnd);
    if (tailSpan.length >= 8 && countNonWs(tailSpan) >= 5) {
      endOffset = lastFEnd;
      tailOk = true;
    }
  } else {
    const fWindow = finalText.slice(lastFEnd, lastFEnd + 40);
    const fwd = longestCommonPrefixLength(rTail, fWindow);
    if (fwd === rTail.length) {
      addSpan(rTail);
      const fullTail = region.slice(last.rStart, R);
      if (fullTail.length >= 8 && countNonWs(fullTail) >= 5) {
        endOffset = lastFEnd + fwd;
        tailOk = true;
      }
    } else {
      for (let tailLen = rTail.length; tailLen >= Math.min(rTail.length, 3); tailLen--) {
        const tailStr = rTail.slice(rTail.length - tailLen);
        const tailNonWs = countNonWs(tailStr);
        const isLongTail = tailLen >= 8 && tailNonWs >= 5;
        const isCompleteWord = tailLen >= 4 && tailNonWs >= 3 &&
          isWordBoundaryChar(rTail[rTail.length - tailLen - 1] ?? region[lastREnd - 1]);
        if (!isLongTail && !isCompleteWord) continue;

        const firstPos = fWindow.indexOf(tailStr);
        if (firstPos === -1 || fWindow.lastIndexOf(tailStr) !== firstPos) continue;
        const trailingOffset = lastFEnd + firstPos + tailLen;
        if (!isLongTail &&
            (!isWordBoundaryChar(finalText[lastFEnd + firstPos - 1]) || !isWordBoundaryChar(finalText[trailingOffset]))) continue;
        const expectedGap = rTail.length - tailLen;
        if (Math.abs(firstPos - expectedGap) > 8) continue;

        const preGap = longestCommonPrefixLength(rTail.slice(0, expectedGap), fWindow.slice(0, firstPos));
        if (preGap > 0) addSpan(rTail.slice(0, preGap));
        addSpan(tailStr);
        endOffset = trailingOffset;
        tailOk = true;
        break;
      }
    }
  }

  if (!tailOk || endOffset <= 0) return null;
  const coverage = matchedChars / R;
  const jointCoverage = matchedChars / Math.max(R, endOffset - startOffset);
  if (coverage < 0.78 || jointCoverage < 0.72 || matchedNonWs < 16) return null;
  return {
    startOffset,
    skipChars: endOffset,
    inexactChars: Math.max(1, Math.max(R, endOffset - startOffset) - matchedChars) + trimSpaces,
    matchedChars,
    startsAtDraftOpening: first.fStart <= 32 && startOffset <= 4,
  };
}

function matchBreakpointL3(
  doc: string,
  finalText: string,
  sameDocCp: boolean,
  cpLen: number,
  index: Map<number, number[] | null>,
): { skipChars: number; matchedCheckpoint: boolean } | null {
  const minLen = sameDocCp ? 16 : 24;
  const minNonWs = sameDocCp ? 10 : 16;
  if (doc.length < minLen) return null;
  const maxLen = Math.min(doc.length, 96);
  const probeLengths: number[] = [];
  for (let len = maxLen; len >= minLen; len -= 4) probeLengths.push(len);
  if (probeLengths.at(-1) !== minLen) probeLengths.push(minLen);

  for (const probeLen of probeLengths) {
    const probe = doc.slice(doc.length - probeLen);
    if (countNonWs(probe) < minNonWs) continue;
    const pos = finalText.indexOf(probe);
    if (pos === -1 || finalText.lastIndexOf(probe) !== pos) continue;

    let matchStartInDoc = doc.length - probeLen;
    let matchStartInFinal = pos;
    while (matchStartInDoc > 0 && matchStartInFinal > 0 &&
        doc.charCodeAt(matchStartInDoc - 1) === finalText.charCodeAt(matchStartInFinal - 1)) {
      matchStartInDoc--;
      matchStartInFinal--;
    }
    const matchLen = doc.length - matchStartInDoc;
    const endOffset = matchStartInFinal + matchLen;

    if (matchStartInDoc > 0) {
      const prefixDoc = doc.slice(0, matchStartInDoc);
      const searchStart = Math.max(0, matchStartInFinal - matchStartInDoc - 48);
      const precedingFinal = finalText.slice(searchStart, matchStartInFinal);
      let prefixMatched = longestCommonSuffixLength(prefixDoc, precedingFinal);
      const subDocLen = prefixDoc.length - prefixMatched;
      const subFinalEnd = matchStartInFinal - prefixMatched;
      if (subDocLen > 0 && subDocLen < KGRAM_SIZE) {
        let best = 0;
        for (let shift = -2; shift <= 2; shift++) {
          const start = subFinalEnd - subDocLen + shift;
          if (start < searchStart) continue;
          let aligned = 0;
          for (let i = 0; i < subDocLen && start + i < subFinalEnd; i++) {
            if (prefixDoc[i] === finalText[start + i]) aligned++;
          }
          best = Math.max(best, aligned);
        }
        prefixMatched += best;
      } else if (subDocLen >= KGRAM_SIZE && subFinalEnd - searchStart >= KGRAM_SIZE) {
        const expectedBase = Math.max(0, subFinalEnd - subDocLen);
        const maxBand = Math.max(48, Math.round(subDocLen * 0.3));
        const docCovered = new Uint8Array(subDocLen);
        const finalCovered = new Uint8Array(subFinalEnd - searchStart);
        let lastFPos = -1;
        for (let rPos = 0; rPos <= subDocLen - KGRAM_SIZE; rPos++) {
          const positions = index.get(hashKgram(prefixDoc, rPos));
          if (!positions) continue;
          for (const fPos of positions) {
            if (fPos < searchStart || fPos + KGRAM_SIZE > subFinalEnd) continue;
            if (fPos <= lastFPos) continue;
            if (Math.abs(fPos - (expectedBase + rPos)) > maxBand) continue;
            if (!equalKgram(prefixDoc, rPos, finalText, fPos)) continue;
            for (let k = 0; k < KGRAM_SIZE; k++) {
              docCovered[rPos + k] = 1;
              finalCovered[fPos - searchStart + k] = 1;
            }
            lastFPos = fPos;
            break;
          }
        }
        let docCoveredCount = 0;
        for (let i = 0; i < subDocLen; i++) docCoveredCount += docCovered[i]!;
        let finalCoveredCount = 0;
        for (let i = 0; i < finalCovered.length; i++) finalCoveredCount += finalCovered[i]!;
        prefixMatched += Math.min(docCoveredCount, finalCoveredCount);
      }
      if (prefixMatched / prefixDoc.length < 0.5 || (matchLen + prefixMatched) / doc.length < 0.72) continue;
    }

    return {
      skipChars: endOffset,
      matchedCheckpoint: sameDocCp && endOffset === cpLen,
    };
  }
  return null;
}

function buildPrefixTable(pattern: string): Int32Array {
  const lps = new Int32Array(pattern.length);
  for (let i = 1, len = 0; i < pattern.length; ) {
    if (pattern[i] === pattern[len]) {
      lps[i++] = ++len;
    } else if (len > 0) {
      len = lps[len - 1]!;
    } else {
      i++;
    }
  }
  return lps;
}

function matchingSuffixLength(text: string, pattern: string, lps: Int32Array): number {
  let matched = 0;
  for (let i = Math.max(0, text.length - pattern.length); i < text.length; i++) {
    const ch = text[i];
    while (matched > 0 && pattern[matched] !== ch) matched = lps[matched - 1]!;
    if (pattern[matched] === ch) matched++;
  }
  return matched;
}

function hasPendingDraftCorrection(
  segments: readonly TextSegment[],
  finalText: string,
  docVariants: readonly { text: string }[],
): boolean {
  let segFinalEnd = 0;
  for (const segment of segments) {
    const segFinalStart = segFinalEnd;
    segFinalEnd += segment.kind === 'literal' ? segment.text.length : segment.finalText.length;
    if (segment.kind !== 'draft' || segment.draftText === segment.finalText) continue;

    const { draftText } = segment;
    const diffIdx = longestCommonPrefixLength(draftText, segment.finalText);
    const lps = buildPrefixTable(draftText);
    let finalLps: Int32Array | undefined;
    // Bound the lookbehind so even many marked revisions only scan their own text and nearby context.
    const context = finalText.slice(Math.max(0, segFinalStart - 12), segFinalStart);
    for (const { text } of docVariants) {
      const length = matchingSuffixLength(text, draftText, lps);
      if (length <= diffIdx) continue;
      finalLps ??= buildPrefixTable(segment.finalText);
      if (matchingSuffixLength(text, segment.finalText, finalLps) > length) continue;
      if (length >= 10 && countNonWs(draftText.slice(0, length)) >= 6) return true;
      if (length === draftText.length && !text.endsWith(segment.finalText)) return true;

      for (let p = length; p > diffIdx; p = lps[p - 1]!) {
        const start = text.length - p;
        if (context ? start >= context.length && text.startsWith(context, start - context.length) : start === 0) {
          return true;
        }
      }
    }
  }
  return false;
}

export function detectDraftBreakpoint(options: {
  docLeft: string;
  docRight?: string;
  brailleParagraphs?: boolean;
  canvasPosition?: string;
  brailleCropped?: boolean;
  rawDraft: string;
  draftMarkup: boolean;
  checkpoint?: { fileId: string; documentTab: string; finalText?: string; confirmedText: string } | null;
  fileId?: string;
  documentTab?: string;
}): BreakpointMatch | null {
  const canonDoc = canonicalizeBreakpointDoc(options.docLeft);
  if (!canonDoc) return null;

  const inspected = inspectText(options.rawDraft);
  if (inspected.issue || !inspected.text) return null;

  let segments: TextSegment[];
  try {
    segments = parseSegments(inspected.text, options.draftMarkup);
  } catch {
    return null;
  }
  const finalText = segments.map((segment) => segment.kind === 'literal' ? segment.text : segment.finalText).join('');
  if (!finalText) return null;

  const cp = options.checkpoint;
  const confirmedText =
    cp &&
    options.fileId &&
    options.documentTab &&
    cp.fileId === options.fileId &&
    cp.documentTab === options.documentTab &&
    cp.finalText === finalText ? canonicalizeBreakpointDoc(cp.confirmedText) : '';
  const sameDocCp = confirmedText.length > 0 && finalText.startsWith(confirmedText);
  const cpLen = sameDocCp ? confirmedText.length : 0;
  const brailleCropped = options.brailleCropped === true ||
    (options.brailleParagraphs === true && (parseCanvasPosition(options.canvasPosition)?.page ?? 0) > 0);

  // Build candidate trimmed variants (0, 1, 2 trailing ASCII spaces absorbed after user deletions)
  const docVariants: Array<{ text: string; trim: number }> = [{ text: canonDoc, trim: 0 }];
  for (let trim = 1; trim <= 2; trim++) {
    if (canonDoc.length > trim && canonDoc[canonDoc.length - trim] === ' ') {
      const sliced = canonDoc.slice(0, canonDoc.length - trim);
      if (countNonWs(sliced) > 0) docVariants.push({ text: sliced, trim });
    } else {
      break;
    }
  }

  // A checkpoint can describe temporary text before planned backspaces, possibly followed by a partial next batch.
  if (confirmedText && !sameDocCp) {
    const cpDivergeAt = longestCommonPrefixLength(confirmedText, finalText);
    const matchesPendingTempCheckpoint = docVariants.some(({ text }) => {
      const idx = text.lastIndexOf(confirmedText);
      if (idx !== -1 && text.length - (idx + confirmedText.length) <= 24) return true;
      if (!brailleCropped) return false;
      const minTailOverlap = Math.max(8, confirmedText.length - cpDivergeAt);
      const maxExtra = Math.min(24, text.length - minTailOverlap);
      for (let extra = 0; extra <= maxExtra; extra++) {
        const tailSlice = text.slice(0, text.length - extra);
        if (countNonWs(tailSlice) >= 4 && confirmedText.endsWith(tailSlice)) return true;
      }
      return false;
    });
    if (matchesPendingTempCheckpoint) return null;
  }

  // Precompute KMP arrays once for finalText
  const m = finalText.length;
  const lps = buildPrefixTable(finalText);
  const nonWsPrefix = new Int32Array(m + 1);
  for (let i = 0; i < m; i++) {
    nonWsPrefix[i + 1] = nonWsPrefix[i]! + (/\s/.test(finalText[i]!) ? 0 : 1);
  }

  let match: BreakpointMatch | null = null;
  let weakCheckpointMatch: BreakpointMatch | null = null;
  let repeatedSuffixSkip = 0;

  // L1: Exact contiguous substring or KMP suffix-prefix match
  const allowInteriorL1 = brailleCropped || sameDocCp;
  for (const variant of docVariants) {
    const l1 = matchBreakpointL1(variant.text, finalText, sameDocCp, cpLen, allowInteriorL1, lps, nonWsPrefix);
    if (l1.kind === 'exact') {
      if (repeatedSuffixSkip > 0 && l1.suffixOnly) continue;
      match = buildBreakpointMatch(
        finalText,
        l1.skipChars,
        l1.matchedCheckpoint,
        'exact',
        variant.trim > 0 ? variant.trim : undefined,
      );
      repeatedSuffixSkip = l1.suffixOnly && variant.text.length >= l1.skipChars + 8 &&
        finalText.indexOf(finalText.slice(0, l1.skipChars), 1) !== -1 ? l1.skipChars : 0;
      if (repeatedSuffixSkip === 0) break;
    }
    if (l1.kind === 'ambiguous') return null;
    if (l1.kind === 'weak_checkpoint' && !weakCheckpointMatch) {
      weakCheckpointMatch = buildBreakpointMatch(
        finalText,
        l1.skipChars,
        l1.matchedCheckpoint,
        'exact',
        variant.trim > 0 ? variant.trim : undefined,
      );
    }
  }

  // L2 & L3: Align the read if L1 missed or only matched a repeated opening at the tail.
  if (!match || repeatedSuffixSkip > 0) {
    // The temporary wording of a marked revision can share most of its ending with the final text.
    if (hasPendingDraftCorrection(segments, finalText, docVariants)) return null;

    const kgramIndex = buildKgramIndex(finalText);
    // Try the full read first. If extra spaces obscure a repeated phrase, try its bare ending
    // before treating part of the trailing space as written draft text.
    const alignmentVariants = repeatedSuffixSkip > 0
      ? [docVariants[0]!, ...docVariants.slice(1).reverse()]
      : docVariants;
    for (const variant of alignmentVariants) {
      const l2 = matchBreakpointL2(variant.text, finalText, kgramIndex, variant.trim, sameDocCp, cpLen);
      if (l2 === 'ambiguous') return null;
      if (l2 && l2.matchedChars > repeatedSuffixSkip && l2.skipChars > repeatedSuffixSkip) {
        match = buildBreakpointMatch(
          finalText,
          l2.skipChars,
          sameDocCp && l2.skipChars === cpLen,
          'aligned',
          l2.inexactChars,
        );
        break;
      }
    }

    if (!match && (sameDocCp || brailleCropped)) {
      for (const variant of docVariants) {
        const l3 = matchBreakpointL3(variant.text, finalText, sameDocCp, cpLen, kgramIndex);
        if (l3) {
          match = buildBreakpointMatch(
            finalText,
            l3.skipChars,
            l3.matchedCheckpoint,
            'tail',
            variant.trim > 0 ? variant.trim : undefined,
          );
          break;
        }
      }
    }
  }

  if (!match) match = weakCheckpointMatch;
  if (!match) return null;

  // L4: Cursor position sanity check using docRight when breakpoint is not complete
  if (!match.alreadyComplete && options.docRight) {
    const canonRight = canonicalizeBreakpointDoc(options.docRight);
    const remainingFinal = finalText.slice(match.skipChars);
    const overlapLen = longestCommonPrefixLength(canonRight, remainingFinal);
    const longPrefixOverlap = overlapLen >= 12 && countNonWs(canonRight.slice(0, overlapLen)) >= 8;
    const fullRemainderPresent = remainingFinal.length > 0 &&
      overlapLen === remainingFinal.length &&
      (isWordBoundaryChar(remainingFinal.at(-1)) || isWordBoundaryChar(canonRight[remainingFinal.length]));
    const fullDocTailPresent = canonRight.length > 0 &&
      overlapLen === canonRight.length &&
      countNonWs(canonRight) >= 2 &&
      (isWordBoundaryChar(canonRight.at(-1)) || isWordBoundaryChar(remainingFinal[canonRight.length]));
    if (fullRemainderPresent) {
      match = { ...match, cursorInMiddle: true, remainderAlreadyPresent: true };
    } else if (longPrefixOverlap || fullDocTailPresent) {
      match = { ...match, cursorInMiddle: true };
    }
  }

  return match;
}

export function sliceDraftAfterFinalChars(rawDraft: string, skipFinalChars: number, draftMarkup: boolean): string {
  const { text, issue } = inspectText(rawDraft);
  if (issue) throw new Error(issue);
  if (skipFinalChars <= 0) return text;
  const segments = parseSegments(text, draftMarkup);
  let remainingToSkip = skipFinalChars;
  const out: string[] = [];
  for (const segment of segments) {
    const segFinal = segment.kind === 'draft' ? segment.finalText : segment.text;
    if (remainingToSkip === 0) {
      if (segment.kind === 'draft') {
        out.push(`[[draft: ${segment.draftText} => ${segment.finalText}]]`);
      } else {
        out.push(segment.text);
      }
    } else if (remainingToSkip >= segFinal.length) {
      remainingToSkip -= segFinal.length;
    } else {
      out.push(segFinal.slice(remainingToSkip));
      remainingToSkip = 0;
    }
  }
  return out.join('');
}

function longestCommonPrefixLength(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a[i] === b[i]) i++;
  return i;
}

export function matchWindow(
  snapshot: BodySnapshot,
  anchor: Anchor,
  inserted: string,
  previous?: ReadWindow,
  prior = inserted,
  lowWatermark?: number,
): ReadWindow | undefined {
  if (snapshot.editorNode !== anchor.editorNode || snapshot.caret < 0 || snapshot.caret > snapshot.text.length) return undefined;
  const at = anchor.left.length + inserted.length;
  const expected = anchor.left + inserted + anchor.right;
  const start = at - snapshot.caret;
  const end = start + snapshot.text.length;
  if (start < 0 || end > expected.length ||
      !matchesRange(snapshot.text, expected, start, anchor.left.length, at, snapshot.brailleParagraphs === true)) return undefined;
  if (start === 0 && end === expected.length) return { start, end };
  if (!previous || !snapshot.brailleParagraphs || !snapshot.canvasPosition) return undefined;

  const priorAt = anchor.left.length + prior.length;
  const commonPrefix = longestCommonPrefixLength(prior, inserted);
  const structuralLow = anchor.left.length + commonPrefix;
  const effectiveLow = Math.max(
    0,
    lowWatermark === undefined ? Math.min(at, priorAt, structuralLow) : Math.min(at, priorAt, structuralLow, lowWatermark),
  );
  const edited = prior !== inserted || (lowWatermark !== undefined && lowWatermark < Math.min(at, priorAt));
  if (edited && (previous.end < priorAt || previous.start > priorAt)) return undefined;
  if (edited && start >= effectiveLow && end <= at) return undefined;
  const delta = at - priorAt;
  // Intersect the two observed ranges strictly outside the touched region [effectiveLow, max(at, priorAt)].
  const leftStart = Math.max(start, previous.start);
  const leftEnd = Math.min(end, previous.end, effectiveLow);
  const left = leftEnd > leftStart ? expected.slice(leftStart, leftEnd) : '';
  const rightStart = Math.max(at, start, previous.start + delta);
  const rightEnd = Math.min(end, previous.end + delta);
  const right = rightEnd > rightStart ? expected.slice(rightStart, rightEnd) : '';
  const normalizedExpected = normalizeBrailleOverlap(expected);
  return hasUniqueBrailleOverlap(normalizedExpected, left) || hasUniqueBrailleOverlap(normalizedExpected, right)
    ? { start, end }
    : undefined;
}

export function matchesBody(snapshot: BodySnapshot, anchor: Anchor, inserted: string): boolean {
  return matchWindow(snapshot, anchor, inserted) !== undefined;
}

export function describeDifference(snapshot: BodySnapshot, anchor: Anchor, inserted: string) {
  if (snapshot.editorNode !== anchor.editorNode || snapshot.caret < anchor.left.length ||
      snapshot.text.length - snapshot.caret !== anchor.right.length) return undefined;
  const expected = anchor.left + inserted + anchor.right;
  const insertedFrom = anchor.left.length;
  const insertedTo = insertedFrom + inserted.length;
  const braille = snapshot.brailleParagraphs === true;
  const { leftWsStart, rightWsEnd } = brailleBoundarySpaces(expected, insertedFrom, insertedTo);
  if (!matchesRange(snapshot.text.slice(0, insertedFrom), expected, 0, insertedFrom, insertedTo, braille, leftWsStart, rightWsEnd) ||
      !matchesRange(snapshot.text.slice(snapshot.caret), expected, insertedTo, insertedFrom, insertedTo, braille, leftWsStart, rightWsEnd)) {
    return undefined;
  }
  const observed = snapshot.text.slice(anchor.left.length, snapshot.caret);
  let offset = 0;
  while (offset < observed.length && offset < inserted.length &&
      isEquivalentBrailleChar(observed[offset], expected, insertedFrom + offset, insertedFrom, insertedTo, braille, leftWsStart, rightWsEnd)) {
    offset++;
  }
  if (offset === observed.length && offset === inserted.length) return undefined;
  const intended = offset < inserted.length ? JSON.stringify(inserted.slice(offset, offset + 16)) : '段尾';
  const actual = offset < observed.length ? JSON.stringify(observed.slice(offset, offset + 16)) : '段尾';
  return `新增正文第 ${offset + 1} 个字符起有差异。预期 ${intended}，实际读到 ${actual}。请检查 Docs 自动更正和替换设置。`;
}

const shiftedDigits = ')!@#$%^&*(';
const punctuation = [
  ['`', '~', 'Backquote', 192], ['-', '_', 'Minus', 189], ['=', '+', 'Equal', 187],
  ['[', '{', 'BracketLeft', 219], [']', '}', 'BracketRight', 221], ['\\', '|', 'Backslash', 220],
  [';', ':', 'Semicolon', 186], ["'", '"', 'Quote', 222], [',', '<', 'Comma', 188],
  ['.', '>', 'Period', 190], ['/', '?', 'Slash', 191],
] as const;

export function keyParameters(step: Step) {
  if (step.kind === 'backspace') return { key: 'Backspace', code: 'Backspace', nativeCode: 8, modifiers: 0 };
  if (step.kind === 'enter') return { key: 'Enter', code: 'Enter', nativeCode: 13, modifiers: 0, text: '\r', unmodifiedText: '\r' };
  const character = step.character;
  const upper = character.toUpperCase();
  const key = { key: character, text: character };
  if (/^[A-Z]$/.test(upper)) {
    return { ...key, code: `Key${upper}`, nativeCode: upper.charCodeAt(0),
      modifiers: upper === character ? 8 : 0, unmodifiedText: upper.toLowerCase() };
  }
  if (character === ' ') return { ...key, code: 'Space', nativeCode: 32, modifiers: 0, unmodifiedText: ' ' };
  const shiftedDigit = shiftedDigits.indexOf(character);
  if (/^[0-9]$/.test(character) || shiftedDigit !== -1) {
    const digit = shiftedDigit === -1 ? character : String(shiftedDigit);
    return { ...key, code: `Digit${digit}`, nativeCode: digit.charCodeAt(0),
      modifiers: shiftedDigit === -1 ? 0 : 8, unmodifiedText: digit };
  }
  const physical = punctuation.find(([plain, shifted]) => character === plain || character === shifted);
  if (!physical) throw new Error('Unsupported physical key');
  const [plain, shifted, code, nativeCode] = physical;
  return { ...key, code, nativeCode, modifiers: character === shifted ? 8 : 0, unmodifiedText: plain };
}

export type KeySpec = ReturnType<typeof keyParameters>;

export interface KeyTiming {
  readonly ikiMs: number;
  readonly dwellMs: number;
}

export interface StepBatch {
  readonly startIndex: number;
  readonly endIndex: number;
  readonly steps: readonly Step[];
  readonly timings: readonly KeyTiming[];
  readonly before: string;
  readonly after: string;
}

export function splitBatches(
  steps: readonly Step[],
  timings: readonly KeyTiming[],
  maxBatchSize = 8,
  baseOffset = 0,
): StepBatch[] {
  if (steps.length !== timings.length) {
    throw new Error(`Batch timing length mismatch: expected ${steps.length}, got ${timings.length}`);
  }
  if (steps.length === 0) return [];
  const cap = Math.max(1, maxBatchSize);
  const batches: StepBatch[] = [];
  let batchStart = 0;

  const flush = (batchEnd: number) => {
    const sliceSteps = steps.slice(batchStart, batchEnd);
    const sliceTimings = timings.slice(batchStart, batchEnd);
    batches.push({
      startIndex: baseOffset + batchStart,
      endIndex: baseOffset + batchEnd,
      steps: sliceSteps,
      timings: sliceTimings,
      before: sliceSteps[0]!.before,
      after: sliceSteps.at(-1)!.after,
    });
  };

  for (let i = 0; i < steps.length; i++) {
    const step = steps[i]!;
    const timing = timings[i]!;
    if (i > batchStart) {
      const prev = steps[i - 1]!;
      const backspaceBoundary = (step.kind === 'backspace') !== (prev.kind === 'backspace');
      const longPauseBoundary = timing.ikiMs >= 350;
      if (backspaceBoundary || longPauseBoundary) {
        flush(i);
        batchStart = i;
      }
    }

    const currentLen = i - batchStart + 1;
    const isBoundaryAfter =
      currentLen >= cap ||
      step.kind === 'enter' ||
      (step.kind === 'character' && (step.character === ' ' || /[.!?;:]/.test(step.character)));

    if (isBoundaryAfter) {
      flush(i + 1);
      batchStart = i + 1;
    }
  }

  if (batchStart < steps.length) {
    flush(steps.length);
  }

  return batches;
}

export interface ExtractedBatchSlice {
  readonly actualSlice: string;
  readonly docStart: number;
}

export function extractBatchActualSlice(
  snapshot: BodySnapshot,
  anchor: Anchor,
  beforeInserted: string,
  lowWatermark: number,
  previousReadWindow: ReadWindow,
): ExtractedBatchSlice | undefined {
  if (snapshot.editorNode !== anchor.editorNode || snapshot.caret < 0 || snapshot.caret > snapshot.text.length) {
    return undefined;
  }
  const priorDoc = anchor.left + beforeInserted + anchor.right;
  const prefixEnd = Math.min(lowWatermark, anchor.left.length + beforeInserted.length);
  const rightStart = anchor.left.length + beforeInserted.length;
  const braille = snapshot.brailleParagraphs === true;
  const prefixBounds = brailleBoundarySpaces(priorDoc, anchor.left.length, prefixEnd);
  const rightBounds = brailleBoundarySpaces(priorDoc, anchor.left.length, rightStart);
  const rightTail = snapshot.text.slice(snapshot.caret);

  if (previousReadWindow.start === 0 && previousReadWindow.end === priorDoc.length) {
    if (snapshot.caret >= prefixEnd &&
        rightTail.length === anchor.right.length &&
        matchesRange(rightTail, priorDoc, rightStart, anchor.left.length, rightStart, braille, rightBounds.leftWsStart, rightBounds.rightWsEnd) &&
        matchesRange(snapshot.text.slice(0, prefixEnd), priorDoc, 0, anchor.left.length, prefixEnd, braille, prefixBounds.leftWsStart, prefixBounds.rightWsEnd)) {
      return { actualSlice: snapshot.text.slice(prefixEnd, snapshot.caret), docStart: 0 };
    }
  }

  if (!braille || snapshot.canvasPosition === undefined) return undefined;
  if (rightTail.length > anchor.right.length ||
      !matchesRange(rightTail, priorDoc, rightStart, anchor.left.length, rightStart, true, rightBounds.leftWsStart, rightBounds.rightWsEnd)) {
    return undefined;
  }

  const minStart = previousReadWindow.start;
  const maxStart = prefixEnd - 16;
  if (maxStart < minStart) return undefined;

  const normalizedPriorDoc = normalizeBrailleOverlap(priorDoc);
  let match: ExtractedBatchSlice | undefined;
  for (let docStart = minStart; docStart <= maxStart; docStart++) {
    const prefixLen = prefixEnd - docStart;
    if (prefixLen > snapshot.caret) continue;
    if (!matchesRange(snapshot.text.slice(0, prefixLen), priorDoc, docStart, anchor.left.length, prefixEnd, true, prefixBounds.leftWsStart, prefixBounds.rightWsEnd)) {
      continue;
    }
    if (!hasUniqueBrailleOverlap(normalizedPriorDoc, priorDoc.slice(docStart, prefixEnd))) {
      continue;
    }
    if (match !== undefined) return undefined;
    match = {
      actualSlice: snapshot.text.slice(prefixLen, snapshot.caret),
      docStart,
    };
  }

  return match;
}

export type BatchRecoveryPlan =
  | { readonly kind: 'append'; readonly backspaces: 0; readonly text: string }
  | { readonly kind: 'heal'; readonly reactionDelayMs: number; readonly backspaces: number; readonly text: string }
  | { readonly kind: 'reconcile' };

function isPeriodRightBoundary(ch: string | undefined, braille: boolean): boolean {
  return ch === undefined || ch === ' ' || ch === '\n' || (braille && ch === '\u00a0');
}

function isSafeSentencePeriod(slice: string, leftContext: string, braille: boolean, liveRightChar?: string, nextChar?: string): boolean {
  for (let i = 0; i < slice.length; i++) {
    if (slice[i] !== '.') continue;
    const prev = i > 0 ? slice[i - 1] : leftContext.at(-1);
    const next = i + 1 < slice.length ? slice[i + 1] : nextChar;
    if (!prev || !/[a-zA-Z]/.test(prev)) return false;
    if (!isPeriodRightBoundary(next, braille)) return false;
    if (i + 1 === slice.length && !isPeriodRightBoundary(liveRightChar, braille)) return false;

    // Both right neighbors allow a sentence break. Check the rest of the token to the left.
    const beforePeriod = leftContext + slice.slice(0, i);
    for (let j = beforePeriod.length - 1; j >= 0 && !/\s/.test(beforePeriod[j]!); j--) {
      if (/[./@]/.test(beforePeriod[j]!)) return false;
    }
  }
  return true;
}

function isSubsequence(candidate: string, target: string, braille: boolean): boolean {
  if (candidate.length > target.length) return false;
  let j = 0;
  for (let i = 0; i < candidate.length; i++) {
    const ch = candidate[i]!;
    while (j < target.length && !(target[j] === ch || (braille && isSmartQuoteMatch(ch, target[j])) ||
        (braille && isSpaceOrNbsp(ch) && isSpaceOrNbsp(target[j])))) {
      j++;
    }
    if (j >= target.length) return false;
    j++;
  }
  return true;
}

export function planBatchRecovery(options: {
  actualSlice: string;
  expectedSlice: string;
  beforeSlice: string;
  braille: boolean;
  leftContext?: string;
  liveRightChar?: string;
  nextChar?: string;
}): BatchRecoveryPlan {
  const { actualSlice, expectedSlice, beforeSlice, braille, leftContext = '', liveRightChar, nextChar } = options;

  let lcpLen = 0;
  const minLen = Math.min(actualSlice.length, expectedSlice.length);
  while (lcpLen < minLen) {
    const actualChar = actualSlice[lcpLen];
    const expectedChar = expectedSlice[lcpLen];
    const exact = actualChar === expectedChar;
    const brailleMatch = braille && (
      isSmartQuoteMatch(actualChar, expectedChar) ||
      (isSpaceOrNbsp(actualChar) && isSpaceOrNbsp(expectedChar))
    );
    if (!exact && !brailleMatch) break;
    lcpLen++;
  }

  const extraActual = actualSlice.slice(lcpLen);
  const missingExpected = expectedSlice.slice(lcpLen);

  // Tail drop: actualSlice is a strict prefix of expectedSlice (no backspaces needed)
  if (extraActual.length === 0 && missingExpected.length > 0 && missingExpected.length <= 8) {
    if (missingExpected.includes('.') && !isSafeSentencePeriod(expectedSlice, leftContext, braille, liveRightChar, nextChar)) {
      return { kind: 'reconcile' };
    }
    return { kind: 'append', backspaces: 0, text: missingExpected };
  }

  if (extraActual.length === 0) return { kind: 'reconcile' };

  if (extraActual.length > 8 || missingExpected.length > 8) {
    return { kind: 'reconcile' };
  }
  if (extraActual.includes('\n') || missingExpected.includes('\n')) {
    return { kind: 'reconcile' };
  }
  const alwaysSensitive = /["'\-()\u2018\u2019\u201c\u201d]|http|www\./i;
  if (alwaysSensitive.test(extraActual) || alwaysSensitive.test(missingExpected) ||
      /http|www\./i.test(actualSlice) || /http|www\./i.test(expectedSlice) || /http|www\./i.test(beforeSlice)) {
    return { kind: 'reconcile' };
  }
  if (!isSafeSentencePeriod(actualSlice, leftContext, braille, liveRightChar, nextChar) ||
      !isSafeSentencePeriod(expectedSlice, leftContext, braille, liveRightChar, nextChar) ||
      !isSafeSentencePeriod(beforeSlice, leftContext, braille, liveRightChar, nextChar)) {
    return { kind: 'reconcile' };
  }

  const expectedTail = expectedSlice.slice(lcpLen);
  const beforeTail = beforeSlice.slice(lcpLen);
  const matchesDroppedInsert = isSubsequence(extraActual, expectedTail, braille);
  const matchesDroppedBackspace = extraActual === beforeTail || isSubsequence(extraActual, beforeTail, braille);
  if (!matchesDroppedInsert && !matchesDroppedBackspace) {
    return { kind: 'reconcile' };
  }

  return {
    kind: 'heal',
    reactionDelayMs: 280,
    backspaces: extraActual.length,
    text: missingExpected,
  };
}
