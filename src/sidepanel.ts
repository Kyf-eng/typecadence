import {
  activeQueueItem,
  addQueueItem,
  createDefaultQueueState,
  nextPendingQueueItem,
  normalizeQueueState,
  removeQueueItem,
  selectQueueItem,
  splitActiveQueueItem,
  splitQueueText,
} from './queue.ts';
import {
  DEFAULT_RHYTHM_SETTINGS,
  docsLocation,
  EMPTY_DRAFT,
  PANEL_DRAFT,
  PANEL_QUEUE,
  PANEL_STATE,
  REMAINDER_ALREADY_PRESENT_MESSAGE,
} from './shared.ts';
import type {
  BreakpointSuggestion,
  Draft,
  PanelAction,
  PanelQueueState,
  PanelState,
  Phase,
  RevisionLevel,
  RhythmEngine,
  RhythmTaskMode,
} from './shared.ts';
import { EXPECTED, inspectDraftMarkup, inspectText } from './trajectory.ts';

function element<T extends HTMLElement>(id: string) { return document.getElementById(id) as T; }

const statusPill = element<HTMLSpanElement>('status');
const message = element<HTMLParagraphElement>('message');
const check = element<HTMLButtonElement>('check');
const start = element<HTMLButtonElement>('start');
const pause = element<HTMLButtonElement>('pause');
const resume = element<HTMLButtonElement>('resume');
const stop = element<HTMLButtonElement>('stop');
const moveBack = element<HTMLButtonElement>('return');
const nextQuestion = element<HTMLButtonElement>('next-question');
const readContextBtn = element<HTMLButtonElement>('read-context');
const blur = element<HTMLInputElement>('blur');

const tabWrite = element<HTMLButtonElement>('tab-write');
const tabSettings = element<HTMLButtonElement>('tab-settings');
const panelWrite = element<HTMLElement>('panel-write');
const panelSettings = element<HTMLElement>('panel-settings');

const modeSingle = element<HTMLButtonElement>('mode-single');
const modeQueue = element<HTMLButtonElement>('mode-queue');
const queueBar = element<HTMLDivElement>('queue-bar');
const queuePills = element<HTMLDivElement>('queue-pills');
const queueAdd = element<HTMLButtonElement>('queue-add');
const queueSplit = element<HTMLButtonElement>('queue-split');
const splitHint = element<HTMLDivElement>('split-hint');
const splitToQueue = element<HTMLButtonElement>('split-to-queue');

const promptStrip = element<HTMLDivElement>('prompt-strip');
const promptText = element<HTMLParagraphElement>('prompt-text');
const promptClear = element<HTMLButtonElement>('prompt-clear');

const anchorStrip = element<HTMLDivElement>('anchor-strip');
const anchorBefore = element<HTMLSpanElement>('anchor-before');
const anchorAfter = element<HTMLSpanElement>('anchor-after');

const prefCard = element<HTMLDivElement>('preferences');
const prefDetailsBtn = element<HTMLButtonElement>('pref-details-btn');
const prefHelpBody = element<HTMLParagraphElement>('pref-help-body');
const review = element<HTMLInputElement>('review-preferences');
const reviewLabel = element<HTMLSpanElement>('review-label');

const rhythmEngine = element<HTMLSelectElement>('rhythm-engine');
const rhythmMode = element<HTMLSelectElement>('rhythm-mode');
const revisionLevel = element<HTMLSelectElement>('revision-level');
const rhythmModeNote = element<HTMLParagraphElement>('rhythm-mode-note');
const rhythmWpm = element<HTMLInputElement>('rhythm-wpm');
const rhythmWpmValue = element<HTMLOutputElement>('rhythm-wpm-value');
const rhythmBadge = element<HTMLSpanElement>('rhythm-badge');
const rhythmStatus = element<HTMLParagraphElement>('rhythm-status');
const rhythmFallback = element<HTMLParagraphElement>('rhythm-fallback');

const progressWrap = element<HTMLDivElement>('progress-wrap');
const etaRemaining = element<HTMLSpanElement>('eta-remaining');
const retriesPill = element<HTMLSpanElement>('retries-pill');

const help = element<HTMLElement>('accessibility-help');
const windowNote = element<HTMLParagraphElement>('window-note');
const textarea = element<HTMLTextAreaElement>('draft');
const fixture = element<HTMLButtonElement>('fixture');
const preview = element<HTMLPreElement>('sample');
const previewToggle = element<HTMLButtonElement>('preview-toggle');
const clearDraftBtn = element<HTMLButtonElement>('clear-draft-btn');
const clearDraftLabel = element<HTMLSpanElement>('clear-draft-label');
const clearStorageBtn = element<HTMLButtonElement>('clear-storage-btn');
const breakpointStrip = element<HTMLDivElement>('breakpoint-strip');
const breakpointTitle = element<HTMLSpanElement>('breakpoint-title');
const breakpointBadge = element<HTMLSpanElement>('breakpoint-badge');
const breakpointProgressFill = element<HTMLDivElement>('breakpoint-progress-fill');
const breakpointNote = element<HTMLParagraphElement>('breakpoint-note');
const breakpointBefore = element<HTMLSpanElement>('breakpoint-before');
const breakpointAfter = element<HTMLSpanElement>('breakpoint-after');
const dismissBreakpointBtn = element<HTMLButtonElement>('dismiss-breakpoint');
const applyBreakpointBtn = element<HTMLButtonElement>('apply-breakpoint');
const markDoneBreakpointBtn = element<HTMLButtonElement>('mark-done-breakpoint');

const labels: Record<Phase, string> = {
  idle: '等待检查',
  checking: '正在检查',
  ready: '可以开始',
  blocked: '检查未通过',
  starting: '正在准备',
  running: '正在输入',
  loading: '等待加载',
  pausing: '正在暂停',
  paused: '已暂停',
  reconcile: '正文待核对',
  stopping: '正在停止',
  stopped: '已停止',
  complete: '正文已确认',
};

const phaseTones: Record<Phase, 'idle' | 'ready' | 'active' | 'warn' | 'danger' | 'ok'> = {
  idle: 'idle',
  checking: 'active',
  ready: 'ready',
  blocked: 'danger',
  starting: 'active',
  running: 'active',
  loading: 'warn',
  pausing: 'warn',
  paused: 'warn',
  reconcile: 'warn',
  stopping: 'warn',
  stopped: 'idle',
  complete: 'ok',
};

const REVISION_OVERHEAD: Record<RevisionLevel, number> = {
  none: 1.0,
  low: 1.12,
  normal: 1.24,
  high: 1.38,
};

let view: PanelState | undefined;
let activeDocId: number | null = null;
let activeDocWindowId: number | null = null;
let autoOpenPanelUntil = 0;
let autoOpenFromWindowId: number | null = null;
let lastAutoOpenedWindowId: number | null = null;
let selectionQuery = 0;
let draft = EMPTY_DRAFT;
let analysis = inspectText(draft.text);
let draftIssue = '';
let draftCount = 0;
let editPending = 0;
let queuePending = 0;
let applyPending = 0;
let shownDiagnostics = '';
let queueState: PanelQueueState = createDefaultQueueState('single');
let activeTab: 'write' | 'settings' = 'write';
let prefExpanded = false;
let hiddenSinglePrompt = false;
let lastPromptSnippetSeen = '';
let prevPhase: Phase | undefined;
let clearDraftConfirmTimer: ReturnType<typeof setTimeout> | undefined;
let clearStorageConfirmTimer: ReturnType<typeof setTimeout> | undefined;
let clearDraftArmed = false;
let clearStorageArmed = false;
let previewOpen = false;

function estimateSeconds(chars: number, targetWpm: number, rev: RevisionLevel, isFixture: boolean): number {
  if (chars <= 0) return 0;
  const charsPerSec = Math.max(1, (targetWpm * 5) / 60);
  const multiplier = isFixture ? 1.0 : (REVISION_OVERHEAD[rev] ?? 1.24) * 1.05;
  return Math.max(1, Math.round((chars * multiplier) / charsPerSec));
}

function formatDurationChinese(seconds: number): string {
  if (seconds <= 0) return '0 秒';
  if (seconds < 60) return `约 ${seconds} 秒`;
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return secs > 0 ? `约 ${mins} 分 ${secs} 秒` : `约 ${mins} 分`;
}

function formatCountdown(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = String(seconds % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

function setActiveTab(tab: 'write' | 'settings') {
  activeTab = tab;
  const writeActive = tab === 'write';
  tabWrite.classList.toggle('is-active', writeActive);
  tabSettings.classList.toggle('is-active', !writeActive);
  tabWrite.setAttribute('aria-selected', String(writeActive));
  tabSettings.setAttribute('aria-selected', String(!writeActive));
  panelWrite.hidden = !writeActive;
  panelSettings.hidden = writeActive;
}

function saveQueue(next: PanelQueueState) {
  queueState = next;
  queuePending++;
  void chrome.storage.local.set({ [PANEL_QUEUE]: next }).catch(() => undefined).finally(() => {
    queuePending--;
  });
}

function setPreviewOpen(open: boolean) {
  previewOpen = open;
  preview.hidden = !open;
  previewToggle.setAttribute('aria-expanded', String(open));
}

function resetClearConfirm(which: 'draft' | 'storage') {
  if (which === 'draft') {
    clearDraftArmed = false;
    clearTimeout(clearDraftConfirmTimer);
    clearDraftConfirmTimer = undefined;
    clearDraftLabel.textContent = '清空';
    clearDraftBtn.classList.remove('is-armed');
  } else {
    clearStorageArmed = false;
    clearTimeout(clearStorageConfirmTimer);
    clearStorageConfirmTimer = undefined;
    clearStorageBtn.textContent = '清空本地草稿与队列';
  }
}

function updateClearButtonsVisibility(locked: boolean) {
  const hasAnythingStored = Boolean(draft.text) ||
    queueState.mode === 'queue' ||
    queueState.items.length > 1 ||
    Boolean(queueState.items[0]?.text) ||
    Boolean(queueState.items[0]?.prompt);
  clearDraftBtn.hidden = locked || !hasAnythingStored;
  clearStorageBtn.disabled = locked;
  if (locked) {
    resetClearConfirm('draft');
    resetClearConfirm('storage');
  }
}

async function performClearAllStorage() {
  resetClearConfirm('draft');
  resetClearConfirm('storage');
  queuePending++;
  editPending++;
  try {
    const nextState = await send({ type: 'panel', action: 'clearStorage' });
    if (nextState?.phase === 'idle' && nextState.message === '已清空本机保存的草稿、队列与断点记录。') {
      queueState = createDefaultQueueState('single');
      hiddenSinglePrompt = false;
      lastPromptSnippetSeen = '';
      setPreviewOpen(false);
      showDraft(EMPTY_DRAFT);
    }
  } finally {
    queuePending--;
    editPending--;
  }
}

function updateTextMeta() {
  const wpm = Number(rhythmWpm.value) || view?.rhythmTargetWpm || DEFAULT_RHYTHM_SETTINGS.targetWpm;
  const rev = (revisionLevel.value as RevisionLevel) || view?.revisionLevel || DEFAULT_RHYTHM_SETTINGS.revisionLevel;
  const eta = estimateSeconds(analysis.count, wpm, rev, draft.fixture);
  const parts = [`${analysis.count} 字`, `${analysis.paragraphs} 段`];
  if (eta > 0) parts.push(formatDurationChinese(eta));
  if (draftCount > 0) parts.push(`${draftCount} 处改写`);
  element('text-count').textContent = parts.join(' · ');
}

function showDraft(value: Draft) {
  draft = value;
  if (textarea.value !== draft.text) textarea.value = draft.text;
  analysis = inspectText(draft.text);
  const markup = !draft.fixture && !draft.linear
    ? inspectDraftMarkup(analysis.text)
    : { preview: analysis.text, draftCount: 0, issue: '' };
  draftIssue = markup.issue;
  draftCount = markup.draftCount;
  const effectiveIssue = analysis.issue || draftIssue;
  updateTextMeta();
  const issue = element('text-issue');
  issue.textContent = effectiveIssue;
  issue.hidden = !effectiveIssue;
  textarea.setAttribute('aria-invalid', String(Boolean(effectiveIssue)));
  preview.textContent = markup.preview;
  element('fixture-note').hidden = !draft.fixture;
  renderQueueUI();
  updateClearButtonsVisibility(textarea.readOnly);
  if (view) render(view);
}

async function editText(text: string, fixtureFlag: boolean) {
  const value = { text, fixture: fixtureFlag, revision: crypto.randomUUID() };
  editPending++;
  showDraft(value);
  try {
    await send({ type: 'panel', action: 'edit', draft: value });
  } finally {
    editPending--;
  }
}

function setProgress(id: string, value: number, total: number) {
  element<HTMLOutputElement>(id).value = `${value} / ${total}`;
  const bar = element<HTMLProgressElement>(`${id}-bar`);
  bar.max = Math.max(total, 1);
  bar.value = value;
}

function syncSegGroup(containerId: string, activeValue: string, disabled: boolean) {
  const container = element(containerId);
  for (const btn of Array.from(container.querySelectorAll<HTMLButtonElement>('button[data-value]'))) {
    const active = btn.dataset.value === activeValue;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
    btn.disabled = disabled;
  }
}

function renderPreferencesUI(reviewed: boolean, locked: boolean) {
  review.checked = reviewed;
  review.disabled = locked;
  prefCard.dataset.reviewed = String(reviewed);
  reviewLabel.textContent = reviewed ? 'Docs 偏好已确认' : '我已核对 Docs 偏好设置';
  prefDetailsBtn.hidden = !reviewed;
  if (!reviewed) {
    prefExpanded = false;
    prefHelpBody.hidden = false;
  } else {
    prefHelpBody.hidden = !prefExpanded;
    prefDetailsBtn.textContent = prefExpanded ? '收起说明' : '核对说明';
  }
}

function renderQueueUI() {
  const locked = textarea.readOnly;
  const isQueue = queueState.mode === 'queue';
  modeSingle.classList.toggle('is-active', !isQueue);
  modeQueue.classList.toggle('is-active', isQueue);
  modeSingle.setAttribute('aria-pressed', String(!isQueue));
  modeQueue.setAttribute('aria-pressed', String(isQueue));
  modeSingle.disabled = locked;
  modeQueue.disabled = locked;

  queueBar.hidden = !isQueue;
  const hasSplitSegments = !draft.fixture && splitQueueText(textarea.value).length > 1;
  splitHint.hidden = isQueue || !hasSplitSegments || locked;

  if (isQueue) {
    queueAdd.disabled = locked;
    queueSplit.disabled = locked || !hasSplitSegments;
    const chips = queueState.items.map((item) => {
      const chip = document.createElement('div');
      const isActive = item.id === queueState.activeId;
      chip.className = `queue-chip${isActive ? ' is-active' : ''}${item.status === 'done' ? ' is-done' : ''}`;
      chip.setAttribute('role', 'listitem');

      const pill = document.createElement('button');
      pill.type = 'button';
      pill.className = 'queue-pill';
      pill.disabled = locked;
      const mark = item.status === 'done' ? ' ✓' : isActive ? ' ●' : '';
      pill.textContent = `${item.label}${mark}`;
      pill.onclick = () => {
        if (textarea.readOnly || item.id === queueState.activeId) return;
        const next = selectQueueItem(queueState, item.id);
        saveQueue(next);
        renderQueueUI();
        void editText(item.text, false);
      };
      chip.append(pill);

      if (queueState.items.length > 1) {
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'queue-del';
        del.textContent = '×';
        del.disabled = locked;
        del.setAttribute('aria-label', `删除 ${item.label}`);
        del.onclick = () => {
          if (textarea.readOnly || queueState.items.length <= 1) return;
          const prevActive = queueState.activeId;
          const next = removeQueueItem(queueState, item.id);
          saveQueue(next);
          renderQueueUI();
          if (prevActive === item.id) {
            void editText(activeQueueItem(next).text, false);
          }
        };
        chip.append(del);
      }
      return chip;
    });
    queuePills.replaceChildren(...chips);
  }

  const activeItem = activeQueueItem(queueState);
  const displayedPrompt = isQueue
    ? activeItem.prompt
    : (hiddenSinglePrompt ? '' : (view?.promptSnippet ?? ''));
  promptStrip.hidden = !displayedPrompt;
  promptText.textContent = displayedPrompt;
  promptClear.disabled = locked;
  updateClearButtonsVisibility(locked);
}

function getActiveBreakpoint(state: PanelState): BreakpointSuggestion | null {
  const bp = state.breakpoint;
  const tabMatches = activeDocId === null || bp?.tabId === activeDocId;
  if (!bp || bp.draftRevision !== draft.revision || !tabMatches) return null;
  return bp;
}

function renderBreakpointUI(state: PanelState, locked: boolean) {
  const bp = getActiveBreakpoint(state);
  const show = Boolean(bp && (!locked || applyPending > 0));
  breakpointStrip.hidden = !show;
  applyBreakpointBtn.disabled = locked;
  markDoneBreakpointBtn.disabled = locked;
  dismissBreakpointBtn.disabled = locked;
  if (!show || !bp) return;

  const pct = bp.totalFinalChars > 0 ? Math.min(100, Math.round((bp.skipChars / bp.totalFinalChars) * 100)) : 0;
  breakpointStrip.classList.toggle('is-complete', bp.alreadyComplete);
  breakpointProgressFill.style.width = `${bp.alreadyComplete ? 100 : pct}%`;

  if (bp.alreadyComplete) {
    breakpointTitle.textContent = `已扫描文档：本段全部 ${bp.totalFinalChars} 字已写入完成`;
  } else {
    breakpointTitle.textContent = `已写 ${bp.skipChars} / ${bp.totalFinalChars} 字 · ${pct}%`;
  }

  breakpointBadge.hidden = false;
  if (bp.matchedCheckpoint) {
    breakpointBadge.textContent = '与上次一致';
    breakpointBadge.dataset.tone = 'ok';
  } else if (bp.matchMode === 'aligned') {
    breakpointBadge.textContent = '全文对照';
    breakpointBadge.dataset.tone = 'accent';
  } else if (bp.matchMode === 'tail') {
    breakpointBadge.textContent = '尾部对照';
    breakpointBadge.dataset.tone = 'accent';
  } else {
    breakpointBadge.textContent = '精确匹配';
    breakpointBadge.dataset.tone = 'accent';
  }

  if (bp.remainderAlreadyPresent || bp.cursorInMiddle) {
    breakpointNote.hidden = false;
    breakpointNote.dataset.tone = 'warn';
    breakpointNote.textContent = bp.remainderAlreadyPresent
      ? REMAINDER_ALREADY_PRESENT_MESSAGE
      : '光标疑似在已写文字中间，请将光标移至已写正文末尾后点「重检」';
  } else if (bp.inexactChars && bp.inexactChars > 0) {
    breakpointNote.hidden = false;
    breakpointNote.dataset.tone = 'muted';
    breakpointNote.textContent = `前文约有 ${bp.inexactChars} 处微调，已对齐到当前末尾`;
  } else {
    breakpointNote.hidden = true;
    breakpointNote.textContent = '';
  }

  breakpointBefore.textContent = bp.beforeTail ? bp.beforeTail.replace(/\r?\n/g, ' ↵ ') : '草稿开头';
  breakpointAfter.textContent = bp.alreadyComplete
    ? '（已达草稿末尾）'
    : (bp.afterHead.replace(/\r?\n/g, ' ↵ ') || '草稿末尾');
  const canMarkDone = bp.alreadyComplete || bp.remainderAlreadyPresent;
  applyBreakpointBtn.hidden = Boolean(canMarkDone);
  applyBreakpointBtn.textContent = '仅裁剪草稿';
  const showMarkDone = Boolean(canMarkDone) && queueState.mode === 'queue';
  markDoneBreakpointBtn.hidden = !showMarkDone;
  markDoneBreakpointBtn.classList.toggle('is-highlight', showMarkDone);
  dismissBreakpointBtn.textContent = canMarkDone ? '忽略' : '从头重写';
}

function renderAnchorUI(state: PanelState) {
  const before = (state.contextBefore ?? '').replace(/\r?\n/g, ' ↵ ').trim();
  const after = (state.contextAfter ?? '').replace(/\r?\n/g, ' ↵ ').trim();
  const visible = Boolean(before || after);
  anchorStrip.hidden = !visible;
  if (visible) {
    anchorBefore.textContent = before || '文档开头';
    anchorAfter.textContent = after || '段尾';
  }
}

function renderRhythm(state: PanelState, locked: boolean) {
  const engine = state.rhythmEngine ?? DEFAULT_RHYTHM_SETTINGS.engine;
  const wpm = state.rhythmTargetWpm ?? DEFAULT_RHYTHM_SETTINGS.targetWpm;
  const mode = state.rhythmTaskMode ?? DEFAULT_RHYTHM_SETTINGS.taskMode;
  const revLevel = state.revisionLevel ?? DEFAULT_RHYTHM_SETTINGS.revisionLevel;
  const modeText = mode === 'copy' ? '抄写对照' : '自由写作';

  if (document.activeElement !== rhythmEngine) rhythmEngine.value = engine;
  if (document.activeElement !== rhythmMode) rhythmMode.value = mode;
  if (document.activeElement !== revisionLevel) revisionLevel.value = revLevel;
  if (document.activeElement !== rhythmWpm) {
    rhythmWpm.value = String(wpm);
    rhythmWpmValue.value = `${wpm} WPM`;
  }

  rhythmEngine.disabled = locked;
  revisionLevel.disabled = locked;
  rhythmWpm.disabled = locked;
  rhythmMode.disabled = locked || engine === 'heuristic';
  rhythmModeNote.hidden = engine !== 'heuristic';

  syncSegGroup('engine-seg', engine, locked);
  syncSegGroup('mode-seg', mode, locked || engine === 'heuristic');
  syncSegGroup('revision-seg', revLevel, locked);

  const latencyText = state.rhythmLatencyMs !== null ? ` · 推理耗时 ${state.rhythmLatencyMs}ms` : '';
  const fallback = state.rhythmFallbackReason;
  rhythmFallback.textContent = fallback ?? '';
  rhythmFallback.hidden = !fallback;
  rhythmBadge.classList.toggle('warn', Boolean(fallback));

  if (state.activeRhythmEngine === 'plan') {
    rhythmBadge.textContent = '夹具';
    rhythmStatus.textContent = '当前实际生效：回归夹具固定时序（Plan）。';
  } else if (state.activeRhythmEngine === 'onnx') {
    rhythmBadge.textContent = 'ONNX 已生效';
    rhythmStatus.textContent = `当前实际生效：本地 RhythmGPT-1M（${wpm} WPM · ${modeText}${latencyText}）。`;
  } else if (state.activeRhythmEngine === 'heuristic') {
    if (fallback) {
      rhythmBadge.textContent = '已降级 · 规则';
      rhythmStatus.textContent = `当前实际生效：规则引擎 Heuristic（${wpm} WPM，ONNX 已自动降级）。`;
    } else {
      rhythmBadge.textContent = '规则已生效';
      rhythmStatus.textContent = `当前实际生效：规则引擎 Heuristic（${wpm} WPM${latencyText}）。`;
    }
  } else if (engine === 'onnx') {
    rhythmBadge.textContent = 'ONNX 默认';
    rhythmStatus.textContent = `待命中：将使用本地 RhythmGPT-1M（${wpm} WPM · ${modeText}），异常时自动降级规则引擎。`;
  } else {
    rhythmBadge.textContent = '规则引擎';
    rhythmStatus.textContent = `待命中：将使用规则引擎 Heuristic（${wpm} WPM）。`;
  }
  updateTextMeta();
}

function renderContextualActions(state: PanelState, inTask: boolean, valid: boolean) {
  const phase = state.phase;
  const hasNext = queueState.mode === 'queue' ? nextPendingQueueItem(queueState) : undefined;

  const isIdleLike = phase === 'idle' || phase === 'blocked';
  const isChecking = phase === 'checking';
  const isReady = phase === 'ready';
  const isActive = ['starting', 'running', 'loading'].includes(phase);
  const isPausedLike = ['paused', 'reconcile', 'pausing', 'stopping'].includes(phase);
  const isFinished = phase === 'complete' || phase === 'stopped';

  const activeBp = getActiveBreakpoint(state);
  const middlePause = Boolean(isReady && activeBp && activeBp.cursorInMiddle && !activeBp.remainderAlreadyPresent && !activeBp.alreadyComplete);
  check.disabled = textarea.readOnly || !valid;
  check.textContent = isChecking ? '正在检查…' : isReady || isFinished ? '重检' : '检查光标位置';
  check.hidden = !(isIdleLike || isChecking || isReady || isFinished);
  check.classList.toggle('primary', isIdleLike || isChecking || middlePause || (isFinished && !hasNext && !state.canReturn));

  start.disabled = textarea.readOnly || !isReady || !valid || state.checkedTabId !== activeDocId || state.checkedRevision !== draft.revision;
  start.hidden = !isReady;
  if (isReady && activeBp) {
    if (activeBp.alreadyComplete || activeBp.remainderAlreadyPresent) {
      start.textContent = '仍从头重写';
      start.classList.remove('primary');
    } else if (activeBp.cursorInMiddle) {
      start.textContent = '请先移光标重检';
      start.classList.remove('primary');
    } else {
      start.textContent = `从断点续写（余 ${activeBp.remainingChars} 字）`;
      start.classList.add('primary');
    }
  } else {
    start.textContent = '开始写入';
    start.classList.add('primary');
  }

  pause.disabled = !isActive;
  pause.hidden = !isActive;

  resume.disabled = !state.canResume;
  resume.textContent = phase === 'reconcile' ? '继续核对' : '继续';
  resume.hidden = !isPausedLike;

  stop.disabled = !inTask || phase === 'stopping';
  stop.hidden = !(isActive || isPausedLike);

  nextQuestion.hidden = !(isFinished && Boolean(hasNext));
  nextQuestion.disabled = textarea.readOnly;
  if (hasNext) {
    nextQuestion.textContent = `继续下一题 · ${hasNext.label}`;
  }

  moveBack.hidden = !state.canReturn || inTask || isChecking;
  moveBack.disabled = applyPending > 0;
  moveBack.classList.toggle('primary', isFinished && !hasNext && state.canReturn);
}

function render(state: PanelState) {
  if (state.promptSnippet && state.promptSnippet !== lastPromptSnippetSeen) {
    lastPromptSnippetSeen = state.promptSnippet;
    hiddenSinglePrompt = false;
    if (queueState.mode === 'queue') {
      const current = activeQueueItem(queueState);
      if (current.prompt !== state.promptSnippet) {
        current.prompt = state.promptSnippet;
        saveQueue({ ...queueState, items: [...queueState.items] });
      }
    }
  }

  if (prevPhase !== 'complete' && state.phase === 'complete' && queueState.mode === 'queue') {
    const active = activeQueueItem(queueState);
    if (active.status !== 'done') {
      active.status = 'done';
      saveQueue({ ...queueState, items: [...queueState.items] });
    }
  }
  prevPhase = state.phase;

  statusPill.textContent = labels[state.phase];
  statusPill.dataset.tone = phaseTones[state.phase];
  if (view?.message !== state.message || message.textContent !== state.message) {
    message.textContent = state.message;
  }

  const lines = state.diagnostics?.map((event) => [
    event.time, event.event, event.stage,
    `${event.sent} 派发／${event.confirmed} 确认／${event.retries ?? 0} 补发`,
    event.guarded ? '守卫已启用' : '守卫未启用',
    event.fileId, event.documentTab, event.documentId,
    event.page ? `第 ${event.page} 页` : '', event.detail,
  ].filter(Boolean).join(' · '));
  const log = lines?.length ? lines.join('\n') : '开始后可查看加载、导航、跨页和中断记录。';
  if (shownDiagnostics !== log) {
    shownDiagnostics = log;
    element('diagnostics').replaceChildren(...(lines?.length ? [...lines].reverse() : [log]).map((line) => {
      const item = document.createElement('li');
      item.textContent = line;
      return item;
    }));
  }

  view = state;
  setProgress('sent', state.sent, state.total);
  setProgress('confirmed', state.confirmed, state.total);
  element<HTMLOutputElement>('retries').value = String(state.retries);
  retriesPill.hidden = state.retries <= 0;

  const inTask = ['starting', 'running', 'loading', 'pausing', 'paused', 'reconcile', 'stopping'].includes(state.phase);
  const showProgress = inTask || state.phase === 'complete' || state.phase === 'stopped';
  progressWrap.hidden = !showProgress;
  if (showProgress && state.total > 0) {
    const remainingSteps = Math.max(0, state.total - state.confirmed);
    if (remainingSteps === 0) {
      etaRemaining.textContent = ' · 已完成';
    } else {
      const wpm = state.rhythmTargetWpm || DEFAULT_RHYTHM_SETTINGS.targetWpm;
      const remSec = Math.max(1, Math.round(remainingSteps / Math.max(1, (wpm * 5) / 60)));
      etaRemaining.textContent = ` · 约剩 ${formatCountdown(remSec)}`;
    }
  } else {
    etaRemaining.textContent = '';
  }

  if (state.preferencesReviewed && !review.checked) {
    review.checked = true;
  }

  const valid = analysis.count > 0 && !analysis.issue && !draftIssue && review.checked && activeDocId !== null;
  textarea.readOnly = inTask || state.phase === 'checking' || applyPending > 0;
  fixture.disabled = textarea.readOnly;
  readContextBtn.disabled = textarea.readOnly || activeDocId === null;
  blur.disabled = false;
  blur.checked = state.pauseOnBlur;

  renderPreferencesUI(review.checked, textarea.readOnly);
  renderRhythm(state, textarea.readOnly);
  renderBreakpointUI(state, textarea.readOnly);
  renderAnchorUI(state);
  renderQueueUI();
  updateClearButtonsVisibility(textarea.readOnly);
  renderContextualActions(state, inTask, valid);

  help.hidden = !state.accessibilityHelp;
  windowNote.hidden = !inTask;

  if (
    state.activeWindowId !== null &&
    state.activeWindowId !== autoOpenFromWindowId &&
    state.activeWindowId !== lastAutoOpenedWindowId &&
    Date.now() <= autoOpenPanelUntil
  ) {
    lastAutoOpenedWindowId = state.activeWindowId;
    autoOpenPanelUntil = 0;
    void chrome.sidePanel?.open?.({ windowId: state.activeWindowId }).catch(() => undefined);
  }
}

async function updateSelection() {
  const sequence = ++selectionQuery;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (sequence !== selectionQuery) return;
  activeDocId = tab?.id !== undefined && docsLocation(tab.url) ? tab.id : null;
  activeDocWindowId = tab?.windowId ?? null;
  if (view) render(view);
}

async function send(request: PanelAction): Promise<PanelState | undefined> {
  try {
    const state = await chrome.runtime.sendMessage(request) as PanelState;
    if (state) render(state);
    return state;
  } catch {
    message.textContent = '侧栏暂时无法连接扩展。请重新打开侧栏。';
    return undefined;
  }
}

tabWrite.onclick = () => setActiveTab('write');
tabSettings.onclick = () => setActiveTab('settings');

modeSingle.onclick = () => {
  if (textarea.readOnly || queueState.mode === 'single') return;
  const next = { ...queueState, mode: 'single' as const };
  saveQueue(next);
  renderQueueUI();
  if (view) render(view);
};

modeQueue.onclick = () => {
  if (textarea.readOnly || queueState.mode === 'queue') return;
  const items = queueState.items.map((item) => ({ ...item }));
  if (items.length === 1 && !items[0]!.text && textarea.value) {
    items[0]!.text = textarea.value;
    items[0]!.status = 'pending';
  }
  const next: PanelQueueState = {
    mode: 'queue',
    activeId: queueState.activeId,
    items,
  };
  saveQueue(next);
  const current = activeQueueItem(next);
  renderQueueUI();
  if (current.text !== draft.text) {
    void editText(current.text, false);
  } else if (view) {
    render(view);
  }
};

function runSplitIntoQueue() {
  if (textarea.readOnly) return;
  const { state: next, splitCount } = splitActiveQueueItem(queueState, textarea.value);
  if (splitCount <= 1) return;
  saveQueue(next);
  renderQueueUI();
  void editText(activeQueueItem(next).text, false);
}

queueAdd.onclick = () => {
  if (textarea.readOnly) return;
  const next = addQueueItem(queueState);
  saveQueue(next);
  renderQueueUI();
  void editText(activeQueueItem(next).text, false);
};
queueSplit.onclick = runSplitIntoQueue;
splitToQueue.onclick = runSplitIntoQueue;

promptClear.onclick = () => {
  if (textarea.readOnly) return;
  if (queueState.mode === 'queue') {
    const current = activeQueueItem(queueState);
    current.prompt = '';
    saveQueue({ ...queueState, items: [...queueState.items] });
  } else {
    hiddenSinglePrompt = true;
  }
  renderQueueUI();
};

prefDetailsBtn.onclick = () => {
  prefExpanded = !prefExpanded;
  renderPreferencesUI(review.checked, textarea.readOnly);
};

async function syncDraftAndQueueFromStorage() {
  const previousDraft = draft;
  const previousQueue = queueState;
  const stored = await chrome.storage.local.get([PANEL_DRAFT, PANEL_QUEUE]).catch(() => ({} as Record<string, unknown>));
  if (queueState === previousQueue && stored[PANEL_QUEUE]) {
    queueState = normalizeQueueState(stored[PANEL_QUEUE]);
    renderQueueUI();
  }
  const syncedDraft = (stored[PANEL_DRAFT] as Draft | undefined) ?? draft;
  if (draft === previousDraft && (syncedDraft.revision !== draft.revision || syncedDraft.text !== draft.text)) {
    showDraft(syncedDraft);
  }
}

readContextBtn.onclick = () => void send({ type: 'panel', action: 'readContext', tabId: activeDocId });
check.onclick = () => void send({ type: 'panel', action: 'check', tabId: activeDocId, draft, preferencesReviewed: review.checked });
start.onclick = async () => {
  const bp = view?.phase === 'ready' ? getActiveBreakpoint(view) : null;
  if (bp?.remainderAlreadyPresent) {
    dismissBreakpointBtn.focus();
    return;
  }
  if (bp?.cursorInMiddle) {
    check.focus();
    return;
  }
  autoOpenPanelUntil = Date.now() + 4000;
  autoOpenFromWindowId = activeDocWindowId;
  lastAutoOpenedWindowId = null;
  if (bp && !bp.alreadyComplete && activeDocId !== null) {
    const nextState = await send({
      type: 'panel',
      action: 'startFromBreakpoint',
      tabId: activeDocId,
      preferencesReviewed: review.checked,
      draftRevision: bp.draftRevision,
      skipChars: bp.skipChars,
    });
    await syncDraftAndQueueFromStorage();
    if (nextState) render(nextState);
    return;
  }
  void send({ type: 'panel', action: 'start', tabId: activeDocId, draft, preferencesReviewed: review.checked });
};
pause.onclick = () => void send({ type: 'panel', action: 'pause' });
resume.onclick = () => void send({ type: 'panel', action: 'resume' });
stop.onclick = () => void send({ type: 'panel', action: 'stop' });
moveBack.onclick = () => void send({ type: 'panel', action: 'return' });

dismissBreakpointBtn.onclick = () => void send({ type: 'panel', action: 'dismissBreakpoint' });

applyBreakpointBtn.onclick = async () => {
  if (textarea.readOnly) return;
  applyPending++;
  if (view) render(view);
  let connectionMessage: string | null = null;
  try {
    const nextState = await send({ type: 'panel', action: 'applyBreakpoint', tabId: activeDocId });
    if (!nextState) connectionMessage = message.textContent;
    await syncDraftAndQueueFromStorage();
  } finally {
    applyPending--;
    if (view) render(view);
    if (connectionMessage) message.textContent = connectionMessage;
  }
};

markDoneBreakpointBtn.onclick = () => {
  if (textarea.readOnly || queueState.mode !== 'queue') return;
  const current = activeQueueItem(queueState);
  current.status = 'done';
  const updatedQueue = { ...queueState, items: [...queueState.items] };
  const nextItem = nextPendingQueueItem(updatedQueue);
  if (nextItem) {
    const selected = selectQueueItem(updatedQueue, nextItem.id);
    saveQueue(selected);
    renderQueueUI();
    void send({ type: 'panel', action: 'dismissBreakpoint' });
    void editText(nextItem.text, false);
    return;
  }
  saveQueue(updatedQueue);
  renderQueueUI();
  void send({ type: 'panel', action: 'dismissBreakpoint', clearChecked: true });
};

previewToggle.onclick = () => setPreviewOpen(!previewOpen);

clearDraftBtn.onclick = () => {
  if (textarea.readOnly) return;
  if (!clearDraftArmed) {
    clearDraftArmed = true;
    clearDraftLabel.textContent = queueState.items.length > 1 ? '确认全部清空？' : '确认清空？';
    clearDraftBtn.classList.add('is-armed');
    clearTimeout(clearDraftConfirmTimer);
    clearDraftConfirmTimer = setTimeout(() => resetClearConfirm('draft'), 3000);
    return;
  }
  void performClearAllStorage();
};

clearStorageBtn.onclick = () => {
  if (textarea.readOnly) return;
  if (!clearStorageArmed) {
    clearStorageArmed = true;
    clearStorageBtn.textContent = '再次点击确认清空本地数据';
    clearTimeout(clearStorageConfirmTimer);
    clearStorageConfirmTimer = setTimeout(() => resetClearConfirm('storage'), 3000);
    return;
  }
  void performClearAllStorage();
};

nextQuestion.onclick = () => {
  if (textarea.readOnly) return;
  const nextItem = nextPendingQueueItem(queueState);
  if (!nextItem) return;
  const next = selectQueueItem(queueState, nextItem.id);
  saveQueue(next);
  renderQueueUI();
  void editText(nextItem.text, false);
};

blur.onchange = () => void send({ type: 'panel', action: 'setPauseOnBlur', value: blur.checked });

function saveRhythmSettings() {
  const wpm = Number(rhythmWpm.value);
  rhythmWpmValue.value = `${wpm} WPM`;
  updateTextMeta();
  void send({
    type: 'panel',
    action: 'setRhythmSettings',
    settings: {
      engine: rhythmEngine.value as RhythmEngine,
      targetWpm: wpm,
      taskMode: rhythmMode.value as RhythmTaskMode,
      revisionLevel: revisionLevel.value as RevisionLevel,
    },
  });
}

function bindSegToSelect(containerId: string, selectEl: HTMLSelectElement) {
  const container = element(containerId);
  container.addEventListener('click', (event) => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>('button[data-value]');
    if (!button || button.disabled || selectEl.disabled) return;
    const val = button.dataset.value;
    if (!val || selectEl.value === val) return;
    selectEl.value = val;
    saveRhythmSettings();
  });
}

bindSegToSelect('engine-seg', rhythmEngine);
bindSegToSelect('mode-seg', rhythmMode);
bindSegToSelect('revision-seg', revisionLevel);

rhythmEngine.onchange = saveRhythmSettings;
rhythmMode.onchange = saveRhythmSettings;
revisionLevel.onchange = saveRhythmSettings;
rhythmWpm.oninput = () => {
  rhythmWpmValue.value = `${rhythmWpm.value} WPM`;
  updateTextMeta();
};
rhythmWpm.onchange = saveRhythmSettings;

textarea.oninput = () => {
  if (textarea.readOnly) return;
  const value = textarea.value;
  if (queueState.mode === 'queue') {
    const current = activeQueueItem(queueState);
    current.text = value;
    current.status = 'pending';
    saveQueue({ ...queueState, items: [...queueState.items] });
  }
  void editText(value, false);
};

fixture.onclick = () => {
  if (queueState.mode === 'queue') {
    const next = { ...queueState, mode: 'single' as const };
    saveQueue(next);
  }
  void editText(EXPECTED, true);
};

review.onchange = () => {
  renderPreferencesUI(review.checked, textarea.readOnly);
  void send({ type: 'panel', action: 'setPreferencesReviewed', value: review.checked });
  if (view) render(view);
};

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'session') {
    if (changes[PANEL_STATE]?.newValue) render(changes[PANEL_STATE].newValue as PanelState);
    return;
  }
  if (area !== 'local') return;
  if (PANEL_QUEUE in changes && !queuePending) {
    queueState = changes[PANEL_QUEUE].newValue
      ? normalizeQueueState(changes[PANEL_QUEUE].newValue)
      : createDefaultQueueState('single');
    renderQueueUI();
    if (view) render(view);
  }
  if (PANEL_DRAFT in changes && !editPending) {
    const nextDraft = (changes[PANEL_DRAFT].newValue as Draft | undefined) ?? EMPTY_DRAFT;
    showDraft(nextDraft);
  }
});

chrome.tabs.onActivated.addListener(() => void updateSelection());
chrome.tabs.onUpdated.addListener((_id, change) => { if (change.url !== undefined) void updateSelection(); });
chrome.tabs.onAttached.addListener(() => void updateSelection());
chrome.tabs.onDetached.addListener(() => void updateSelection());

void updateSelection();
showDraft(EMPTY_DRAFT);
void Promise.all([
  chrome.storage.local.get([PANEL_DRAFT, PANEL_QUEUE]),
  chrome.storage.session.get([PANEL_DRAFT, PANEL_QUEUE]),
]).then(([localStored, sessionStored]) => {
  const rawQueue = localStored[PANEL_QUEUE] ?? sessionStored[PANEL_QUEUE];
  if (!localStored[PANEL_QUEUE] && sessionStored[PANEL_QUEUE]) {
    void chrome.storage.local.set({ [PANEL_QUEUE]: sessionStored[PANEL_QUEUE] }).catch(() => undefined);
    void chrome.storage.session.remove(PANEL_QUEUE).catch(() => undefined);
  }
  if (rawQueue) {
    queueState = normalizeQueueState(rawQueue);
    renderQueueUI();
  }
  const rawDraft = (localStored[PANEL_DRAFT] ?? sessionStored[PANEL_DRAFT]) as Draft | undefined;
  if (!draft.revision && rawDraft) showDraft(rawDraft);
});
void send({ type: 'panel', action: 'state' });
