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
  };
}

export interface ReadWindow {
  start: number;
  end: number;
}

function isBrailleSpace(observed: string | undefined, expected: string, at: number) {
  const boundary = (character: string | undefined) => character === undefined || character === '\n' || character === ' ';
  return observed === '\u00a0' && expected[at] === ' ' && (boundary(expected[at - 1]) || boundary(expected[at + 1]));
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
): boolean {
  if (observed === expected[at]) return true;
  if (!braille || at < insertedFrom || at >= insertedTo) return false;
  return isBrailleSpace(observed, expected, at) || isSmartQuoteMatch(observed, expected[at]);
}

function matchesRange(observed: string, expected: string, from: number, insertedFrom: number, insertedTo: number, braille: boolean) {
  if (observed === expected.slice(from, from + observed.length)) return true;
  if (!braille) return false;
  for (let i = 0; i < observed.length; i++) {
    const at = from + i;
    // The verified Docs Braille mirror encodes leading, trailing and repeated ASCII spaces with NBSP,
    // and Docs may convert straight ASCII quotes inside inserted text into typographic smart quotes.
    if (!isEquivalentBrailleChar(observed[i], expected, at, insertedFrom, insertedTo, true)) return false;
  }
  return true;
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
  beforeTail: string;
  afterHead: string;
}

function isBreakpointCharMatch(docChar: string | undefined, draftChar: string | undefined): boolean {
  if (docChar === draftChar) return true;
  if (docChar === '\u00a0' && draftChar === ' ') return true;
  return isSmartQuoteMatch(docChar, draftChar);
}

function matchesEquivSlice(
  docText: string,
  docStart: number,
  draftText: string,
  draftStart: number,
  length: number,
): boolean {
  if (docStart < 0 || draftStart < 0 || docStart + length > docText.length || draftStart + length > draftText.length) {
    return false;
  }
  for (let i = 0; i < length; i++) {
    if (!isBreakpointCharMatch(docText[docStart + i], draftText[draftStart + i])) return false;
  }
  return true;
}

function buildBreakpointMatch(finalText: string, skipChars: number, matchedCheckpoint: boolean): BreakpointMatch {
  const remainingChars = finalText.length - skipChars;
  const beforeTail = finalText.slice(Math.max(0, skipChars - 24), skipChars);
  const afterHead = finalText.slice(skipChars, skipChars + 24);
  return {
    skipChars,
    remainingChars,
    totalFinalChars: finalText.length,
    alreadyComplete: remainingChars === 0,
    matchedCheckpoint,
    beforeTail,
    afterHead,
  };
}

export function detectDraftBreakpoint(options: {
  docLeft: string;
  rawDraft: string;
  draftMarkup: boolean;
  checkpoint?: { fileId: string; documentTab: string; confirmedText: string } | null;
  fileId?: string;
  documentTab?: string;
}): BreakpointMatch | null {
  const docLeft = options.docLeft.replace(/\r\n?/g, '\n');
  if (!docLeft) return null;

  const inspected = inspectText(options.rawDraft);
  if (inspected.issue || !inspected.text) return null;

  let finalText: string;
  if (options.draftMarkup) {
    const markup = inspectDraftMarkup(inspected.text);
    if (markup.issue) return null;
    finalText = markup.preview;
  } else {
    finalText = inspected.text;
  }
  if (!finalText) return null;

  const cp = options.checkpoint;
  const sameDocCp = Boolean(
    cp &&
    options.fileId &&
    options.documentTab &&
    cp.fileId === options.fileId &&
    cp.documentTab === options.documentTab &&
    cp.confirmedText.length > 0 &&
    finalText.startsWith(cp.confirmedText),
  );
  const cpLen = sameDocCp ? cp!.confirmedText.length : 0;

  // Case A: Direct prefix-suffix overlap (uncropped readback before caret)
  for (let k = Math.min(docLeft.length, finalText.length); k >= 1; k--) {
    if (!matchesEquivSlice(docLeft, docLeft.length - k, finalText, 0, k)) continue;
    const checkpointEligible = sameDocCp && k >= Math.max(4, Math.min(cpLen, docLeft.length));
    const fullShortDraft = k === finalText.length && k >= 8;
    const boundaryOk = k >= 24 || docLeft.length === k || !/[a-zA-Z0-9]/.test(docLeft[docLeft.length - k - 1]!);
    const longOverlap = k >= 16 && finalText.slice(0, k).replace(/\s+/g, '').length >= 8 && boundaryOk;
    if (checkpointEligible || fullShortDraft || longOverlap) {
      return buildBreakpointMatch(finalText, k, sameDocCp && k >= cpLen);
    }
  }

  // Case B: Cropped Braille window unique tail match
  if (docLeft.length >= 24) {
    const tailLen = Math.min(docLeft.length, 32);
    const tailSlice = docLeft.slice(docLeft.length - tailLen);
    if (tailSlice.replace(/\s+/g, '').length >= 16 && finalText.length >= tailLen) {
      const matches: number[] = [];
      for (let pos = 0; pos <= finalText.length - tailLen; pos++) {
        if (matchesEquivSlice(docLeft, docLeft.length - tailLen, finalText, pos, tailLen)) {
          matches.push(pos);
          if (matches.length > 1) break;
        }
      }
      if (matches.length === 1) {
        const matchPos = matches[0]!;
        const endOffset = matchPos + tailLen;
        let matchedSpan = tailLen;
        while (
          matchedSpan < docLeft.length &&
          matchedSpan < endOffset &&
          isBreakpointCharMatch(docLeft[docLeft.length - 1 - matchedSpan], finalText[endOffset - 1 - matchedSpan])
        ) {
          matchedSpan++;
        }
        if (
          matchedSpan === docLeft.length ||
          matchedSpan >= 32 ||
          (sameDocCp && endOffset === cpLen && matchedSpan >= 24)
        ) {
          return buildBreakpointMatch(finalText, endOffset, sameDocCp && endOffset === cpLen);
        }
      }
    }
  }

  return null;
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
  const unique = (overlap: string) => overlap.length >= 16 && expected.indexOf(overlap) === expected.lastIndexOf(overlap);
  return unique(left) || unique(right) ? { start, end } : undefined;
}

export function matchesBody(snapshot: BodySnapshot, anchor: Anchor, inserted: string): boolean {
  return matchWindow(snapshot, anchor, inserted) !== undefined;
}

export function describeDifference(snapshot: BodySnapshot, anchor: Anchor, inserted: string) {
  if (snapshot.editorNode !== anchor.editorNode || !snapshot.text.startsWith(anchor.left) ||
      snapshot.text.slice(snapshot.caret) !== anchor.right) return undefined;
  const observed = snapshot.text.slice(anchor.left.length, snapshot.caret);
  const expected = anchor.left + inserted + anchor.right;
  const insertedFrom = anchor.left.length;
  const insertedTo = insertedFrom + inserted.length;
  const braille = snapshot.brailleParagraphs === true;
  let offset = 0;
  while (offset < observed.length && offset < inserted.length &&
      isEquivalentBrailleChar(observed[offset], expected, insertedFrom + offset, insertedFrom, insertedTo, braille)) {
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
  const braille = snapshot.brailleParagraphs === true;

  if (previousReadWindow.start === 0 && previousReadWindow.end === priorDoc.length) {
    if (snapshot.caret >= prefixEnd &&
        snapshot.text.length - snapshot.caret === anchor.right.length &&
        snapshot.text.slice(snapshot.caret) === anchor.right &&
        matchesRange(snapshot.text.slice(0, prefixEnd), priorDoc, 0, anchor.left.length, prefixEnd, braille)) {
      return { actualSlice: snapshot.text.slice(prefixEnd, snapshot.caret), docStart: 0 };
    }
  }

  if (!braille || snapshot.canvasPosition === undefined) return undefined;
  const rightTail = snapshot.text.slice(snapshot.caret);
  if (!anchor.right.startsWith(rightTail)) return undefined;

  const minStart = previousReadWindow.start;
  const maxStart = prefixEnd - 16;
  if (maxStart < minStart) return undefined;

  let match: ExtractedBatchSlice | undefined;
  for (let docStart = minStart; docStart <= maxStart; docStart++) {
    const prefixLen = prefixEnd - docStart;
    if (prefixLen > snapshot.caret) continue;
    if (!matchesRange(snapshot.text.slice(0, prefixLen), priorDoc, docStart, anchor.left.length, prefixEnd, true)) {
      continue;
    }
    const overlap = priorDoc.slice(docStart, prefixEnd);
    if (overlap.length < 16 || priorDoc.indexOf(overlap) !== priorDoc.lastIndexOf(overlap)) {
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

function isSubsequence(candidate: string, target: string, braille: boolean): boolean {
  if (candidate.length > target.length) return false;
  let j = 0;
  for (let i = 0; i < candidate.length; i++) {
    const ch = candidate[i]!;
    while (j < target.length && !(target[j] === ch || (braille && isSmartQuoteMatch(ch, target[j])) ||
        (braille && ch === '\u00a0' && target[j] === ' '))) {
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
}): BatchRecoveryPlan {
  const { actualSlice, expectedSlice, beforeSlice, braille } = options;

  let lcpLen = 0;
  const minLen = Math.min(actualSlice.length, expectedSlice.length);
  while (lcpLen < minLen) {
    const actualChar = actualSlice[lcpLen];
    const expectedChar = expectedSlice[lcpLen];
    const exact = actualChar === expectedChar;
    const brailleMatch = braille && (
      isSmartQuoteMatch(actualChar, expectedChar) ||
      (actualChar === '\u00a0' && expectedChar === ' ')
    );
    if (!exact && !brailleMatch) break;
    lcpLen++;
  }

  const extraActual = actualSlice.slice(lcpLen);
  const missingExpected = expectedSlice.slice(lcpLen);

  // Tail drop: actualSlice is a strict prefix of expectedSlice (no backspaces needed)
  if (extraActual.length === 0 && missingExpected.length > 0 && missingExpected.length <= 8) {
    return { kind: 'append', backspaces: 0, text: missingExpected };
  }

  if (extraActual.length === 0) return { kind: 'reconcile' };

  if (extraActual.length > 8 || missingExpected.length > 8) {
    return { kind: 'reconcile' };
  }
  if (extraActual.includes('\n') || missingExpected.includes('\n')) {
    return { kind: 'reconcile' };
  }
  const sensitive = /["'\-().\u2018\u2019\u201c\u201d]|http/i;
  if (sensitive.test(extraActual) || sensitive.test(missingExpected)) {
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
