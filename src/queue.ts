import type { PanelQueueState, QueueItem, QueueMode } from './shared.ts';

export interface CursorContext {
  contextBefore: string;
  contextAfter: string;
  promptSnippet: string;
}

const CONTEXT_BEFORE_MAX = 120;
const CONTEXT_AFTER_MAX = 80;
const PROMPT_SNIPPET_MAX = 240;
const SHORT_PROMPT_LINE_THRESHOLD = 40;

function isHighSurrogate(ch: string | undefined): boolean {
  return ch !== undefined && ch >= '\uD800' && ch <= '\uDBFF';
}

function isLowSurrogate(ch: string | undefined): boolean {
  return ch !== undefined && ch >= '\uDC00' && ch <= '\uDFFF';
}

export function sliceTailSafe(text: string, maxUnits: number): string {
  if (maxUnits <= 0 || !text) return '';
  if (text.length <= maxUnits) return text;
  let start = text.length - maxUnits;
  if (start > 0 && isLowSurrogate(text[start]) && isHighSurrogate(text[start - 1])) {
    start += 1;
  }
  return text.slice(start);
}

export function sliceHeadSafe(text: string, maxUnits: number): string {
  if (maxUnits <= 0 || !text) return '';
  if (text.length <= maxUnits) return text;
  let end = maxUnits;
  if (end > 0 && isHighSurrogate(text[end - 1]) && isLowSurrogate(text[end])) {
    end -= 1;
  }
  return text.slice(0, end);
}

function clampPromptSnippet(text: string, maxUnits = PROMPT_SNIPPET_MAX): string {
  if (text.length <= maxUnits) return text;
  return `${sliceHeadSafe(text, maxUnits - 1)}…`;
}

/**
 * Extract pure-text cursor context and nearby prompt lines without splitting surrogate pairs.
 */
export function extractCursorContext(left: string, right: string): CursorContext {
  const contextBefore = sliceTailSafe(left, CONTEXT_BEFORE_MAX);
  const contextAfter = sliceHeadSafe(right, CONTEXT_AFTER_MAX);
  const lines = left
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    return { contextBefore, contextAfter, promptSnippet: '' };
  }

  const last = lines[lines.length - 1]!;
  if (last.length < SHORT_PROMPT_LINE_THRESHOLD && lines.length >= 2) {
    const prev = lines[lines.length - 2]!;
    const combined = `${prev}\n${last}`;
    if (combined.length <= PROMPT_SNIPPET_MAX) {
      return { contextBefore, contextAfter, promptSnippet: combined };
    }
    const availablePrev = PROMPT_SNIPPET_MAX - last.length - 2;
    if (availablePrev >= 12) {
      return {
        contextBefore,
        contextAfter,
        promptSnippet: `${sliceHeadSafe(prev, availablePrev)}…\n${last}`,
      };
    }
  }

  return {
    contextBefore,
    contextAfter,
    promptSnippet: clampPromptSnippet(last),
  };
}

/**
 * Split multi-answer text on standalone `---` lines, ignoring blank segments.
 */
export function splitQueueText(raw: string): string[] {
  const normalized = raw.replace(/\r\n?/g, '\n');
  const lines = normalized.split('\n');
  const segments: string[] = [];
  let current: string[] = [];

  const flush = () => {
    while (current.length > 0 && current[0]!.trim().length === 0) {
      current.shift();
    }
    while (current.length > 0 && current[current.length - 1]!.trim().length === 0) {
      current.pop();
    }
    if (current.length > 0) {
      segments.push(current.join('\n'));
    }
    current = [];
  };

  for (const line of lines) {
    if (line.trim() === '---') {
      flush();
    } else {
      current.push(line);
    }
  }
  flush();
  return segments;
}

function makeQueueId(): string {
  return typeof globalThis.crypto?.randomUUID === 'function'
    ? globalThis.crypto.randomUUID()
    : `q-${Math.random().toString(36).slice(2, 10)}`;
}

export function createQueueItem(index: number, overrides: Partial<QueueItem> = {}): QueueItem {
  return {
    id: overrides.id ?? makeQueueId(),
    label: overrides.label ?? `Q${index + 1}`,
    prompt: overrides.prompt ?? '',
    text: overrides.text ?? '',
    status: overrides.status === 'done' ? 'done' : 'pending',
  };
}

export function relabelQueueItems(items: readonly QueueItem[]): QueueItem[] {
  return items.map((item, index) => ({
    ...item,
    label: `Q${index + 1}`,
  }));
}

export function createDefaultQueueState(mode: QueueMode = 'single'): PanelQueueState {
  const first = createQueueItem(0);
  return {
    mode,
    activeId: first.id,
    items: [first],
  };
}

export function normalizeQueueState(raw: unknown): PanelQueueState {
  if (!raw || typeof raw !== 'object') {
    return createDefaultQueueState();
  }
  const candidate = raw as Partial<PanelQueueState>;
  const mode: QueueMode = candidate.mode === 'queue' ? 'queue' : 'single';
  const rawItems: unknown[] = Array.isArray(candidate.items) ? candidate.items : [];
  const validItems: QueueItem[] = rawItems
    .filter((item): item is Partial<QueueItem> => Boolean(item && typeof item === 'object'))
    .map((item, index) => createQueueItem(index, {
      id: typeof item.id === 'string' && item.id ? item.id : undefined,
      prompt: typeof item.prompt === 'string' ? item.prompt : '',
      text: typeof item.text === 'string' ? item.text : '',
      status: item.status === 'done' ? 'done' : 'pending',
    }));

  const items = relabelQueueItems(validItems.length > 0 ? validItems : [createQueueItem(0)]);
  const activeId = items.some((item) => item.id === candidate.activeId) ? candidate.activeId! : items[0]!.id;
  return { mode, activeId, items };
}

export function activeQueueItem(state: PanelQueueState): QueueItem {
  return state.items.find((item) => item.id === state.activeId) ?? state.items[0]!;
}

export function addQueueItem(state: PanelQueueState): PanelQueueState {
  const next = createQueueItem(state.items.length);
  const items = relabelQueueItems([...state.items, next]);
  return {
    ...state,
    activeId: next.id,
    items,
  };
}

export function removeQueueItem(state: PanelQueueState, id: string): PanelQueueState {
  if (state.items.length <= 1) return state;
  const index = state.items.findIndex((item) => item.id === id);
  if (index === -1) return state;
  const remaining = relabelQueueItems(state.items.filter((item) => item.id !== id));
  const activeId = state.activeId === id
    ? remaining[Math.min(index, remaining.length - 1)]!.id
    : state.activeId;
  return {
    ...state,
    activeId,
    items: remaining,
  };
}

export function selectQueueItem(state: PanelQueueState, id: string): PanelQueueState {
  if (!state.items.some((item) => item.id === id)) return state;
  return { ...state, activeId: id };
}

export function splitActiveQueueItem(
  state: PanelQueueState,
  rawText: string,
): { state: PanelQueueState; splitCount: number } {
  const segments = splitQueueText(rawText);
  if (segments.length <= 1) {
    return { state, splitCount: segments.length };
  }
  const activeIndex = Math.max(0, state.items.findIndex((item) => item.id === state.activeId));
  const current = state.items[activeIndex]!;
  const replacement = segments.map((segment, offset) =>
    createQueueItem(activeIndex + offset, {
      id: offset === 0 ? current.id : undefined,
      prompt: offset === 0 ? current.prompt : '',
      text: segment,
      status: 'pending',
    }),
  );
  const merged = relabelQueueItems([
    ...state.items.slice(0, activeIndex),
    ...replacement,
    ...state.items.slice(activeIndex + 1),
  ]);
  return {
    state: {
      mode: 'queue',
      activeId: replacement[0]!.id,
      items: merged,
    },
    splitCount: segments.length,
  };
}

export function nextPendingQueueItem(state: PanelQueueState): QueueItem | undefined {
  const activeIndex = state.items.findIndex((item) => item.id === state.activeId);
  for (let i = activeIndex + 1; i < state.items.length; i++) {
    if (state.items[i]!.status === 'pending') return state.items[i]!;
  }
  return state.items.find((item) => item.id !== state.activeId && item.status === 'pending');
}
