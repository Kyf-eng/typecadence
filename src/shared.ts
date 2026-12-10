export type Phase = 'idle' | 'checking' | 'ready' | 'blocked' | 'starting' | 'running' | 'loading'
  | 'pausing' | 'paused' | 'reconcile' | 'stopping' | 'stopped' | 'complete';

export type RhythmEngine = 'onnx' | 'heuristic';
export type ActiveRhythmEngine = 'onnx' | 'heuristic' | 'plan';
export type RhythmTaskMode = 'compose' | 'copy';
export type RevisionLevel = 'none' | 'low' | 'normal' | 'high';

export interface RhythmSettings {
  engine: RhythmEngine;
  targetWpm: number;
  taskMode: RhythmTaskMode;
  revisionLevel: RevisionLevel;
}

export const DEFAULT_RHYTHM_SETTINGS: RhythmSettings = {
  engine: 'onnx',
  targetWpm: 72,
  taskMode: 'compose',
  revisionLevel: 'normal',
};

const REVISION_LEVELS = new Set<RevisionLevel>(['none', 'low', 'normal', 'high']);

export function normalizeRhythmSettings(input?: Partial<RhythmSettings> | null): RhythmSettings {
  const engine: RhythmEngine = input?.engine === 'heuristic' ? 'heuristic' : 'onnx';
  const rawWpm = typeof input?.targetWpm === 'number' && Number.isFinite(input.targetWpm)
    ? Math.round(input.targetWpm)
    : DEFAULT_RHYTHM_SETTINGS.targetWpm;
  const targetWpm = Math.max(40, Math.min(120, rawWpm));
  const taskMode: RhythmTaskMode = input?.taskMode === 'copy' ? 'copy' : 'compose';
  const revisionLevel: RevisionLevel = input?.revisionLevel && REVISION_LEVELS.has(input.revisionLevel)
    ? input.revisionLevel
    : DEFAULT_RHYTHM_SETTINGS.revisionLevel;
  return { engine, targetWpm, taskMode, revisionLevel };
}

export interface Draft {
  text: string;
  revision: string;
  fixture: boolean;
  linear?: boolean;
  seed?: number;
  draftMarkup?: boolean;
}

export const EMPTY_DRAFT: Draft = { text: '', revision: '', fixture: false };
export const PANEL_DRAFT = 'typingPanelDraft';
export const PANEL_QUEUE = 'typingPanelQueue';
export const PREFERENCES_REVIEWED = 'typingPreferencesReviewed';
export const RUN_CHECKPOINT = 'typingRunCheckpoint';
export const REMAINDER_ALREADY_PRESENT_MESSAGE = '光标后已完整包含剩余正文，请移到文末重检或先忽略后再从头重写';
export const CURSOR_IN_MIDDLE_MESSAGE = '光标疑似在已写文字中间，请将光标移至已写正文末尾并点击「重检」，或点「从头重写」后再开始。';

export interface RunCheckpoint {
  fileId: string;
  documentTab: string;
  draftRevision: string;
  finalText: string;
  confirmedText: string;
  confirmedSteps: number;
  totalSteps: number;
  updatedAt: string;
}

export interface BreakpointSuggestion {
  tabId: number;
  fileId: string;
  documentTab: string;
  draftRevision: string;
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

export type QueueMode = 'single' | 'queue';

export interface QueueItem {
  id: string;
  label: string;
  prompt: string;
  text: string;
  status: 'pending' | 'done';
}

export interface PanelQueueState {
  mode: QueueMode;
  activeId: string;
  items: QueueItem[];
}

export interface Diagnostic {
  time: string;
  event: string;
  stage: '准备' | '派发前' | '确认中' | '完成核对';
  sent: number;
  confirmed: number;
  retries: number;
  guarded: boolean;
  fileId: string;
  documentTab: string;
  documentId: string;
  page?: number;
  detail?: string;
}

export interface PanelState {
  phase: Phase;
  message: string;
  accessibilityHelp: boolean;
  confirmed: number;
  sent: number;
  retries: number;
  total: number;
  checkedTabId: number | null;
  checkedRevision: string | null;
  pauseOnBlur: boolean;
  rhythmEngine: RhythmEngine;
  rhythmTargetWpm: number;
  rhythmTaskMode: RhythmTaskMode;
  revisionLevel: RevisionLevel;
  plannedBackspaces: number;
  activeRhythmEngine: ActiveRhythmEngine | null;
  rhythmFallbackReason: string | null;
  rhythmLatencyMs: number | null;
  canResume: boolean;
  canReturn: boolean;
  activeWindowId: number | null;
  contextBefore: string;
  contextAfter: string;
  promptSnippet: string;
  preferencesReviewed: boolean;
  breakpoint: BreakpointSuggestion | null;
  diagnostics: Diagnostic[];
}

export type PanelAction = { type: 'panel'; action: 'state' | 'pause' | 'resume' | 'stop' | 'return' }
  | { type: 'panel'; action: 'edit'; draft: Draft }
  | { type: 'panel'; action: 'check' | 'start'; tabId: number | null; draft: Draft; preferencesReviewed: boolean }
  | { type: 'panel'; action: 'readContext'; tabId: number | null }
  | { type: 'panel'; action: 'setPreferencesReviewed'; value: boolean }
  | { type: 'panel'; action: 'setPauseOnBlur'; value: boolean }
  | { type: 'panel'; action: 'setRhythmSettings'; settings: Partial<RhythmSettings> }
  | { type: 'panel'; action: 'applyBreakpoint'; tabId?: number | null }
  | { type: 'panel'; action: 'startFromBreakpoint'; tabId: number | null; preferencesReviewed: boolean;
      draftRevision: string; skipChars: number }
  | { type: 'panel'; action: 'dismissBreakpoint'; clearChecked?: boolean }
  | { type: 'panel'; action: 'clearStorage' };

export const PANEL_STATE = 'typingPanelState';
export const GUARD_PORT = 'typing-page-guard';

export interface PageState {
  instance: string;
  url: string;
  documentTabMarker: string | null;
  ambiguousTab: boolean;
  visible: boolean;
  guarded: boolean;
}

export interface Binding {
  tabId: number;
  windowId: number;
  fileId: string;
  documentTab: string;
  documentId: string;
  page: PageState;
}

export interface WindowReturn {
  tabId: number;
  windowId: number;
  originalWindowId: number;
  index: number;
  pinned: boolean;
  groupId: number;
}

export function docsLocation(href: string | undefined) {
  if (!href) return null;
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return null;
  }
  const fileId = /^\/document\/(?:u\/\d+\/)?d\/([\w-]+)\/edit\/?$/.exec(url.pathname)?.[1];
  const documentTab = url.searchParams.get('tab') ?? 't.0';
  if (url.origin !== 'https://docs.google.com' || !fileId || !/^[\w.-]+$/.test(documentTab)) return null;
  const mode = url.searchParams.get('mode');
  if (mode && mode !== 'editing' && mode !== 'edit') return null;
  return { fileId, documentTab };
}

export class TypingError extends Error {
  readonly kind: 'binding' | 'environment' | 'evidence' | 'transport' | 'loading' | 'conversion';
  readonly transient: boolean;
  readonly accessibilityHelp: boolean;

  constructor(
    message: string,
    kind: TypingError['kind'],
    options?: { transient?: boolean; accessibilityHelp?: boolean },
  ) {
    super(message);
    this.kind = kind;
    this.transient = options?.transient ?? false;
    this.accessibilityHelp = options?.accessibilityHelp ?? (kind === 'evidence');
  }
}

export const loadingDocument = new TypingError('Chrome 正在加载。稳定后将重新核对原文档、分頁、正文和光标。', 'loading');
export const navigated = new TypingError('Chrome 已导航或重新加载顶层文档。请停止本次任务并重新检查。', 'binding');
export const changedDocumentTab = new TypingError('Docs 已更换文档分頁。请停止本次任务并重新检查。', 'binding');
