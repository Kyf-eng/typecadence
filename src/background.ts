import { DebuggerSession } from './debugger.ts';
import { activeQueueItem, extractCursorContext, normalizeQueueState } from './queue.ts';
import { HeuristicRhythmProvider, PlanRhythmProvider } from './rhythm.ts';
import type { RhythmProvider } from './rhythm.ts';
import { OffscreenOnnxRhythmProvider } from './rhythm-offscreen.ts';
import { moveBack, TypingRun } from './runner.ts';
import type { BreakpointSource, CheckedTarget } from './runner.ts';
import {
  changedDocumentTab,
  CURSOR_IN_MIDDLE_MESSAGE,
  DEFAULT_RHYTHM_SETTINGS,
  docsLocation,
  EMPTY_DRAFT,
  navigated,
  normalizeRhythmSettings,
  PANEL_DRAFT,
  PANEL_QUEUE,
  PANEL_STATE,
  PREFERENCES_REVIEWED,
  REMAINDER_ALREADY_PRESENT_MESSAGE,
  RUN_CHECKPOINT,
  TypingError,
} from './shared.ts';
import type {
  Binding,
  BreakpointSuggestion,
  Draft,
  PanelAction,
  PanelQueueState,
  PanelState,
  RhythmSettings,
  RunCheckpoint,
  WindowReturn,
} from './shared.ts';
import { readTarget, retryEvidence, samePage, withDeadline } from './target.ts';
import {
  anchorAt,
  compileText,
  detectDraftBreakpoint,
  inspectText,
  sameCanvasPosition,
  sliceDraftAfterFinalChars,
} from './trajectory.ts';
import type { Anchor, TaskPlan } from './trajectory.ts';

const RETURN_RECORD = 'typingWindowReturn';
const DEBUG_TAB = 'typingDebugTab';
const BLUR_SETTING = 'typingPauseOnBlur';
const RHYTHM_SETTING = 'typingRhythmSettings';
const breakpointSaveFailure = '无法保存裁剪后的草稿，请重试。';
const pendingNavigation = new Map<number, string>();
const contextBreakpointSources = new WeakMap<BreakpointSuggestion, BreakpointSource>();
let checked: CheckedTarget | undefined;
let checking: DebuggerSession | undefined;
let checkingTabId: number | null = null;
let readingContext = false;
let applyingBreakpointPromise: Promise<void> | null = null;
let draft = EMPTY_DRAFT;
let run: TypingRun | undefined;
let runCheckpoint: RunCheckpoint | undefined;
let returnRecord: WindowReturn | undefined;
let returning = false;
let lastBadgeText: string | null = null;
let lastBadgeColor: string | null = null;
let view: PanelState = {
  phase: 'idle', message: '输入文本后，把光标放在可编辑的 Google Docs 正文中，再检查插入位置。',
  sent: 0, confirmed: 0, retries: 0, total: 0, checkedTabId: null, checkedRevision: null, pauseOnBlur: false,
  rhythmEngine: DEFAULT_RHYTHM_SETTINGS.engine,
  rhythmTargetWpm: DEFAULT_RHYTHM_SETTINGS.targetWpm,
  rhythmTaskMode: DEFAULT_RHYTHM_SETTINGS.taskMode,
  revisionLevel: DEFAULT_RHYTHM_SETTINGS.revisionLevel,
  plannedBackspaces: 0,
  activeRhythmEngine: null,
  rhythmFallbackReason: null,
  rhythmLatencyMs: null,
  canResume: false, canReturn: false, activeWindowId: null, accessibilityHelp: false,
  contextBefore: '', contextAfter: '', promptSnippet: '', preferencesReviewed: false,
  breakpoint: null,
  diagnostics: [],
};

const ready = restoreState();

function configurePanel() {
  void chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => undefined);
}
chrome.runtime.onInstalled.addListener(configurePanel);
chrome.runtime.onStartup.addListener(configurePanel);
configurePanel();

function publish(change: Partial<PanelState> = {}) {
  const next = { ...view, ...change };
  view = {
    ...next,
    activeWindowId: run?.windowId ?? null,
    canReturn: Boolean(returnRecord && !run && !returning && next.phase !== 'checking'),
  };
  const color = view.phase === 'reconcile' ? '#9A5B13' : view.phase === 'blocked' ? '#A33B2E' : null;
  const text = color ? '!' : '';
  if (text !== lastBadgeText) {
    lastBadgeText = text;
    void chrome.action?.setBadgeText?.({ text }).catch(() => undefined);
  }
  if (color && color !== lastBadgeColor) {
    lastBadgeColor = color;
    void chrome.action?.setBadgeBackgroundColor?.({ color }).catch(() => undefined);
  }
  void chrome.storage.session.set({
    [PANEL_STATE]: view, [RETURN_RECORD]: returnRecord ?? null, [DEBUG_TAB]: run?.tabId ?? checkingTabId ?? null,
  }).catch(() => undefined);
}

async function restoreState() {
  const [local, session] = await Promise.all([
    chrome.storage.local.get([BLUR_SETTING, RHYTHM_SETTING, PREFERENCES_REVIEWED, PANEL_DRAFT, RUN_CHECKPOINT]),
    chrome.storage.session.get([PANEL_STATE, PANEL_DRAFT, RETURN_RECORD, DEBUG_TAB]),
  ]);
  const localDraft = local[PANEL_DRAFT] as Draft | undefined;
  const sessionDraft = session[PANEL_DRAFT] as Draft | undefined;
  if (localDraft) {
    draft = localDraft;
  } else if (sessionDraft) {
    draft = sessionDraft;
    void chrome.storage.local.set({ [PANEL_DRAFT]: draft }).catch(() => undefined);
    void chrome.storage.session.remove(PANEL_DRAFT).catch(() => undefined);
  } else {
    draft = EMPTY_DRAFT;
  }
  runCheckpoint = (local[RUN_CHECKPOINT] as RunCheckpoint | undefined) ?? undefined;
  returnRecord = (session[RETURN_RECORD] as WindowReturn | null | undefined) ?? undefined;
  const debugTabId = session[DEBUG_TAB];
  const previous = session[PANEL_STATE] as PanelState | undefined;
  const pauseOnBlur = local[BLUR_SETTING] === true;
  const preferencesReviewed = local[PREFERENCES_REVIEWED] === true;
  const rhythm = normalizeRhythmSettings(local[RHYTHM_SETTING] as Partial<RhythmSettings> | undefined);
  const rhythmFields = {
    rhythmEngine: rhythm.engine,
    rhythmTargetWpm: rhythm.targetWpm,
    rhythmTaskMode: rhythm.taskMode,
    revisionLevel: rhythm.revisionLevel,
  };
  const contextFields = previous && previous.phase !== 'blocked'
    ? {
        contextBefore: previous.contextBefore ?? '',
        contextAfter: previous.contextAfter ?? '',
        promptSnippet: previous.promptSnippet ?? '',
      }
    : { contextBefore: '', contextAfter: '', promptSnippet: '' };
  if (typeof debugTabId === 'number') {
    // Chrome only accepts these commands for a debugger session owned by this extension.
    await withDeadline(chrome.debugger.sendCommand({ tabId: debugTabId }, 'Emulation.setFocusEmulationEnabled', { enabled: false }),
      1500, '焦点模拟清理超时。').catch(() => undefined);
    await chrome.debugger.detach({ tabId: debugTabId }).catch(() => undefined);
  }
  if (previous && ['starting', 'running', 'loading', 'pausing', 'paused', 'reconcile', 'stopping'].includes(previous.phase)) {
    const interruptedMsg = runCheckpoint && runCheckpoint.confirmedText.length > 0
      ? `扩展会话已重启（上次已确认约前 ${runCheckpoint.confirmedText.length} 字）。请把光标放在上次输入末尾后点「检查光标位置」，可一键从断点继续。`
      : '扩展会话已中断。请查看正文确认最后的输入，再重新检查。';
    publish({ phase: 'stopped', message: interruptedMsg,
      sent: previous.sent, confirmed: previous.confirmed, retries: previous.retries ?? 0,
      total: previous.total, plannedBackspaces: previous.plannedBackspaces ?? 0,
      diagnostics: previous.diagnostics ?? [], pauseOnBlur, preferencesReviewed, breakpoint: null,
      ...contextFields, ...rhythmFields,
      activeRhythmEngine: previous.activeRhythmEngine ?? null,
      rhythmFallbackReason: previous.rhythmFallbackReason ?? null,
      rhythmLatencyMs: previous.rhythmLatencyMs ?? null });
  } else if (previous && ['complete', 'stopped', 'blocked'].includes(previous.phase)) {
    publish({ ...previous, retries: previous.retries ?? 0, plannedBackspaces: previous.plannedBackspaces ?? 0,
      pauseOnBlur, preferencesReviewed, breakpoint: previous.breakpoint ?? null, ...contextFields, ...rhythmFields,
      activeRhythmEngine: previous.activeRhythmEngine ?? null,
      rhythmFallbackReason: previous.rhythmFallbackReason ?? null,
      rhythmLatencyMs: previous.rhythmLatencyMs ?? null });
  } else {
    publish({ pauseOnBlur, preferencesReviewed, breakpoint: null, ...contextFields, ...rhythmFields });
  }
}

function saveDraft(value: Draft) {
  draft = value;
  void chrome.storage.local.set({ [PANEL_DRAFT]: draft }).catch(() => undefined);
}

function saveRunCheckpoint(cp: RunCheckpoint | undefined) {
  runCheckpoint = cp;
  if (cp) {
    void chrome.storage.local.set({ [RUN_CHECKPOINT]: cp }).catch(() => undefined);
  } else {
    void chrome.storage.local.remove(RUN_CHECKPOINT).catch(() => undefined);
  }
}

function computeBreakpoint(anchor: Anchor, binding: Binding, currentDraft: Draft): BreakpointSuggestion | null {
  if (currentDraft.fixture || !currentDraft.text.trim()) return null;
  const match = detectDraftBreakpoint({
    docLeft: anchor.left,
    docRight: anchor.right,
    brailleParagraphs: anchor.brailleParagraphs,
    canvasPosition: anchor.canvasPosition,
    rawDraft: currentDraft.text,
    draftMarkup: currentDraft.draftMarkup ?? (!currentDraft.fixture && !currentDraft.linear),
    checkpoint: runCheckpoint,
    fileId: binding.fileId,
    documentTab: binding.documentTab,
  });
  if (!match) return null;
  return {
    tabId: binding.tabId,
    fileId: binding.fileId,
    documentTab: binding.documentTab,
    draftRevision: currentDraft.revision,
    ...match,
  };
}

function sameDraft(left: Draft, right: Draft) {
  return left.revision === right.revision &&
    left.fixture === right.fixture &&
    left.linear === right.linear &&
    left.seed === right.seed &&
    left.draftMarkup === right.draftMarkup &&
    left.text === right.text;
}

function bindBreakpointSource(input: Draft, rawQueue: unknown): BreakpointSource {
  const storedQueue = rawQueue as Partial<PanelQueueState> | undefined;
  const active = storedQueue?.mode === 'queue' ? activeQueueItem(normalizeQueueState(storedQueue)) : undefined;
  return {
    draftRevision: input.revision,
    draftText: input.text,
    queueItemId: active?.text === input.text && active.id === storedQueue?.activeId ? active.id : null,
  };
}

function edit(value: Draft) {
  if (run || sameDraft(draft, value)) return;
  saveDraft(value);
  checked = undefined;
  if (['ready', 'complete', 'stopped', 'blocked'].includes(view.phase)) {
    const clearStaleAnchor = view.phase === 'complete' || view.phase === 'stopped';
    publish({
      phase: 'idle',
      checkedTabId: null,
      checkedRevision: null,
      sent: 0,
      confirmed: 0,
      retries: 0,
      total: 0,
      plannedBackspaces: 0,
      accessibilityHelp: false,
      breakpoint: null,
      ...(clearStaleAnchor ? { contextBefore: '', contextAfter: '', promptSnippet: '' } : {}),
      message: '文本已更改。请重新检查正文和光标。',
    });
  } else if (view.breakpoint) {
    publish({ breakpoint: null });
  }
}

async function readContext(tabId: number | null) {
  if (run || returning || readingContext || view.phase === 'checking') return;
  readingContext = true;
  checkingTabId = tabId;
  let failure: TypingError | undefined;
  let anchor: Anchor | undefined;
  let binding: Binding | undefined;
  let rawQueue: unknown;
  try {
    if (tabId === null) throw new TypingError('请先在当前窗口打开可编辑的 Google Docs 文档。', 'binding');
    const navigationPending = () => pendingNavigation.has(tabId);
    const target = await readTarget(tabId, { injectPageScript: true, allowHiddenBeforeFocus: true, navigationPending });
    binding = target.binding;
    checking = new DebuggerSession(tabId);
    publish({ message: '正在读取光标位置与附近题干。', accessibilityHelp: false });
    await checking.enable();
    const reader = checking;
    const sample = await retryEvidence(() => reader.read());
    const current = (await readTarget(tabId, { allowHiddenBeforeFocus: true, expected: binding, navigationPending })).binding;
    if (current.windowId !== binding.windowId || !samePage(binding, current)) throw navigated;
    anchor = anchorAt(sample);
    rawQueue = (await chrome.storage.local.get(PANEL_QUEUE))[PANEL_QUEUE];
  } catch (problem) {
    failure = problem instanceof TypingError ? problem : new TypingError('暂时无法读取当前光标位置与附近题干。', 'evidence');
  } finally {
    if (checking) {
      await checking.detach().catch(() => {
        failure = new TypingError('Chrome 未确认调试连接已释放。请关闭该标签页的调试连接后重试。', 'transport');
      });
    }
    checking = undefined;
    checkingTabId = null;
    readingContext = false;
  }

  if (failure || !anchor || !binding) {
    checked = undefined;
    publish({
      phase: 'blocked',
      checkedTabId: null,
      checkedRevision: null,
      contextBefore: '',
      contextAfter: '',
      promptSnippet: '',
      breakpoint: null,
      message: failure?.message ?? '未能读回当前光标上下文。',
      accessibilityHelp: failure?.accessibilityHelp ?? false,
    });
    return;
  }

  const ctx = extractCursorContext(anchor.left, anchor.right);
  const stillSameChecked = Boolean(
    checked &&
    view.phase === 'ready' &&
    samePage(checked.binding, binding) &&
    checked.anchor.left === anchor.left &&
    checked.anchor.right === anchor.right &&
    checked.anchor.editorNode === anchor.editorNode &&
    sameCanvasPosition(checked.anchor.canvasPosition, anchor.canvasPosition, 2),
  );
  if (!stillSameChecked) checked = undefined;
  const breakpoint = computeBreakpoint(anchor, binding, draft);
  if (breakpoint && !stillSameChecked) contextBreakpointSources.set(breakpoint, bindBreakpointSource(draft, rawQueue));
  publish({
    phase: stillSameChecked ? 'ready' : 'idle',
    ...(stillSameChecked ? {} : { checkedTabId: null, checkedRevision: null, total: 0, plannedBackspaces: 0 }),
    accessibilityHelp: false,
    contextBefore: ctx.contextBefore,
    contextAfter: ctx.contextAfter,
    promptSnippet: ctx.promptSnippet,
    breakpoint,
    message: ctx.promptSnippet ? '已读回光标上下文与附近题干。' : '已读回光标位置（上方暂无题干内容）。',
  });
}

async function check(tabId: number | null, input: Draft, preferencesReviewed: boolean) {
  if (run || returning || readingContext || view.phase === 'checking') return;
  checked = undefined;
  checkingTabId = tabId;
  saveDraft(input);
  publish({ phase: 'checking', message: '正在读取编辑目标的无障碍正文和光标。', checkedTabId: null,
    checkedRevision: null, accessibilityHelp: false, sent: 0, confirmed: 0, retries: 0, total: 0, plannedBackspaces: 0,
    canResume: false, contextBefore: '', contextAfter: '', promptSnippet: '', breakpoint: null,
    diagnostics: [], activeRhythmEngine: null, rhythmFallbackReason: null, rhythmLatencyMs: null });
  let failure: TypingError | undefined;
  try {
    const { issue, count } = inspectText(input.text);
    if (issue || !count) throw new TypingError(issue || '请先输入要写入的纯文本。', 'environment');
    if (!preferencesReviewed) throw new TypingError('请先核对 Google Docs 的自动更正和替换偏好设置。', 'environment');
    let plan: TaskPlan;
    try {
      plan = compileText(input.text, {
        fixture: input.fixture,
        linear: input.linear,
        seed: input.seed,
        draftMarkup: input.draftMarkup ?? (!input.fixture && !input.linear),
        revisionLevel: view.revisionLevel,
      });
    } catch (error) {
      throw new TypingError(error instanceof Error ? error.message : '输入文本编译失败。', 'environment');
    }
    const plannedBackspaces = plan.steps.filter((step) => step.kind === 'backspace').length;
    publish({ total: plan.steps.length, plannedBackspaces });
    if (tabId === null) throw new TypingError('请先在当前窗口打开可编辑的 Google Docs 文档。', 'binding');
    const source = bindBreakpointSource(input, (await chrome.storage.local.get(PANEL_QUEUE))[PANEL_QUEUE]);
    const navigationPending = () => pendingNavigation.has(tabId);
    const { binding } = await readTarget(tabId, { injectPageScript: true, allowHiddenBeforeFocus: true, navigationPending });
    checking = new DebuggerSession(tabId);
    publish();
    await checking.enable();
    const reader = checking;
    const sample = await retryEvidence(() => reader.read());
    const current = (await readTarget(tabId, { allowHiddenBeforeFocus: true, expected: binding, navigationPending })).binding;
    if (current.windowId !== binding.windowId || !samePage(binding, current)) throw navigated;
    checked = { binding, anchor: anchorAt(sample), plan, source };
  } catch (problem) {
    failure = problem instanceof TypingError ? problem : new TypingError('预检无法确认正文插入边界。', 'evidence');
  } finally {
    if (checking) {
      await checking.detach().catch(() => {
        checked = undefined;
        failure = new TypingError('Chrome 未确认预检调试连接已释放。请关闭该标签页的调试连接后重试。', 'transport');
      });
    }
    checking = undefined;
    checkingTabId = null;
  }
  if (!sameDraft(draft, input)) {
    checked = undefined;
    publish({ phase: 'idle', breakpoint: null, message: '检查期间文本已更改。请重新检查。' });
    return;
  }
  if (failure || !checked) {
    publish({
      phase: 'blocked',
      contextBefore: '',
      contextAfter: '',
      promptSnippet: '',
      breakpoint: null,
      message: failure?.message ?? '预检中断，请重新检查。',
      accessibilityHelp: failure?.accessibilityHelp ?? false,
    });
  } else {
    const ctx = extractCursorContext(checked.anchor.left, checked.anchor.right);
    const breakpoint = computeBreakpoint(checked.anchor, checked.binding, input);
    const plannedBackspaces = checked.plan.steps.filter((step) => step.kind === 'backspace').length;
    const bsPct = checked.plan.text.length > 0
      ? Math.round((plannedBackspaces / checked.plan.text.length) * 1000) / 10
      : 0;
    const planSummary = plannedBackspaces > 0
      ? `（预计 ${checked.plan.steps.length} 步，含 ${plannedBackspaces} 次回删 · ${bsPct}%）`
      : `（共 ${checked.plan.steps.length} 步）`;
    publish({ phase: 'ready', message: `已确认当前正文和折叠光标${planSummary}。开始后会把这一个标签页移入独立窗口。`,
      checkedTabId: checked.binding.tabId, checkedRevision: input.revision, accessibilityHelp: false,
      contextBefore: ctx.contextBefore, contextAfter: ctx.contextAfter, promptSnippet: ctx.promptSnippet, breakpoint });
  }
}

function buildRunRhythm(
  target: CheckedTarget,
  settings: RhythmSettings,
  seed: number | undefined,
  getRun: () => TypingRun | undefined,
): RhythmProvider {
  const isCurrent = () => {
    const activeRun = getRun();
    return Boolean(activeRun && run === activeRun);
  };

  if (target.plan.fixture) {
    const planProvider = new PlanRhythmProvider();
    return {
      name: planProvider.name,
      async predictTimings(steps) {
        const timings = await planProvider.predictTimings(steps);
        if (isCurrent()) {
          publish({ activeRhythmEngine: 'plan', rhythmFallbackReason: null, rhythmLatencyMs: 0 });
          getRun()?.record('节奏引擎', '回归夹具固定时序 (Plan)');
        }
        return timings;
      },
    };
  }

  if (settings.engine === 'heuristic') {
    const heuristic = new HeuristicRhythmProvider({ targetWpm: settings.targetWpm, seed });
    return {
      name: heuristic.name,
      async predictTimings(steps, options) {
        const t0 = performance.now();
        const timings = await heuristic.predictTimings(steps, { targetWpm: settings.targetWpm, seed, ...options });
        const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
        if (isCurrent()) {
          publish({ activeRhythmEngine: 'heuristic', rhythmFallbackReason: null, rhythmLatencyMs: elapsedMs });
          getRun()?.record('节奏引擎', `规则引擎 (Heuristic) · ${settings.targetWpm} WPM · ${elapsedMs}ms`);
        }
        return timings;
      },
    };
  }

  return new OffscreenOnnxRhythmProvider({
    defaultOptions: {
      targetWpm: settings.targetWpm,
      taskMode: settings.taskMode,
      seed,
    },
    fallback: new HeuristicRhythmProvider({ targetWpm: settings.targetWpm, seed }),
    onStatus: (status) => {
      if (!isCurrent()) return;
      publish({
        activeRhythmEngine: status.active,
        rhythmFallbackReason: status.fallbackReason,
        rhythmLatencyMs: status.elapsedMs,
      });
      const modeLabel = settings.taskMode === 'copy' ? '抄写' : '自由写作';
      if (status.active === 'onnx') {
        const latency = status.elapsedMs !== null ? `${status.elapsedMs}ms` : '本地 WASM';
        const cold = status.loadMs && status.loadMs > 0 ? `（冷加载 ${status.loadMs}ms）` : '';
        getRun()?.record('节奏模型就绪', `RhythmGPT-1M · ${settings.targetWpm} WPM · ${modeLabel} · ${latency}${cold}`);
      } else {
        getRun()?.record('节奏引擎降级', status.fallbackReason ?? '已自动降级为规则引擎');
      }
    },
  });
}

function launchCheckedRun(
  targetChecked: CheckedTarget,
  activeDraft: Draft,
  onOpened?: () => void | Promise<void>,
  publishExtras: Partial<PanelState> = {},
) {
  const tabId = targetChecked.binding.tabId;
  const settings = normalizeRhythmSettings({
    engine: view.rhythmEngine,
    targetWpm: view.rhythmTargetWpm,
    taskMode: view.rhythmTaskMode,
    revisionLevel: view.revisionLevel,
  });
  let createdRun: TypingRun | undefined;
  const rhythm = buildRunRhythm(targetChecked, settings, activeDraft.seed, () => createdRun);
  createdRun = new TypingRun({
    checked: targetChecked, existingWindow: returnRecord, pauseOnBlur: () => view.pauseOnBlur, publish,
    navigationPending: () => pendingNavigation.has(tabId),
    rememberWindow: (record) => { returnRecord = record; publish(); },
    onOpened: onOpened ? () => {
      if (run !== createdRun) return;
      return onOpened();
    } : undefined,
    onProgress: ({ confirmed, confirmedText, total, done }) => {
      if (done) {
        saveRunCheckpoint(undefined);
      } else if (confirmed > 0 && confirmedText.length > 0 && !activeDraft.fixture) {
        saveRunCheckpoint({
          fileId: targetChecked.binding.fileId,
          documentTab: targetChecked.binding.documentTab,
          draftRevision: activeDraft.revision,
          finalText: targetChecked.plan.text,
          confirmedText,
          confirmedSteps: confirmed,
          totalSteps: total,
          updatedAt: new Date().toISOString(),
        });
      }
    },
    finished: () => { run = undefined; },
    rhythm,
  });
  run = createdRun;
  checked = undefined;
  publish({
    ...publishExtras,
    activeRhythmEngine: null,
    rhythmFallbackReason: null,
    rhythmLatencyMs: null,
    breakpoint: null,
  });
  run.start();
}

function start(tabId: number | null, input: Draft, preferencesReviewed: boolean) {
  if (!checked || run || returning || view.phase !== 'ready') return;
  if (view.breakpoint?.remainderAlreadyPresent) {
    publish({ message: REMAINDER_ALREADY_PRESENT_MESSAGE });
    return;
  }
  if (!preferencesReviewed || !sameDraft(draft, input)) {
    checked = undefined;
    publish({ phase: 'idle', checkedTabId: null, checkedRevision: null, message: '文本或偏好确认已更改。请重新检查。' });
    return;
  }
  if (checked.binding.tabId !== tabId) {
    publish({ message: '请选择刚通过检查的文档标签页，或在当前文档重新检查。' });
    return;
  }
  launchCheckedRun(checked, input);
}

function verifyTrimSource(expected: BreakpointSource, localStored: Record<string, unknown>): PanelQueueState | undefined {
  const localDraft = localStored[PANEL_DRAFT] as Draft | undefined;
  if (draft.revision !== expected.draftRevision || draft.text !== expected.draftText ||
      (localDraft && (localDraft.revision !== expected.draftRevision || localDraft.text !== expected.draftText))) {
    throw new Error(breakpointSaveFailure);
  }
  const localQueue = localStored[PANEL_QUEUE] as Partial<PanelQueueState> | undefined;
  if (localQueue?.mode !== 'queue') return undefined;
  const queue = normalizeQueueState(localQueue);
  if (expected.queueItemId === null || localQueue.activeId !== expected.queueItemId ||
      queue.activeId !== expected.queueItemId || activeQueueItem(queue).text !== expected.draftText) {
    throw new Error(breakpointSaveFailure);
  }
  return queue;
}

async function persistTrimmedDraft(nextDraft: Draft, expected: BreakpointSource) {
  const localStored = await chrome.storage.local.get([PANEL_DRAFT, PANEL_QUEUE]);
  const queue = verifyTrimSource(expected, localStored);
  const localUpdates: Record<string, unknown> = { [PANEL_DRAFT]: nextDraft };
  if (queue) {
    const active = activeQueueItem(queue);
    active.text = nextDraft.text;
    active.status = 'pending';
    localUpdates[PANEL_QUEUE] = queue;
  }
  await chrome.storage.local.set(localUpdates);
  draft = nextDraft;
  runCheckpoint = undefined;
  await chrome.storage.local.remove(RUN_CHECKPOINT).catch(() => undefined);
}

async function applyBreakpoint(requestTabId?: number | null) {
  if (run || returning || readingContext || view.phase === 'checking') return;
  const bp = view.breakpoint;
  if (!bp || bp.alreadyComplete || bp.skipChars <= 0 || bp.draftRevision !== draft.revision) {
    publish({ breakpoint: null });
    return;
  }
  if (bp.remainderAlreadyPresent) {
    publish({ message: REMAINDER_ALREADY_PRESENT_MESSAGE });
    return;
  }
  if (requestTabId !== undefined && requestTabId !== null && requestTabId !== bp.tabId) {
    publish({
      breakpoint: null,
      message: '当前标签页与断点所属文档不一致，已取消续打。请重新检查光标位置。',
    });
    return;
  }
  const expected = checked?.source ?? contextBreakpointSources.get(bp);
  if (!expected) {
    publish({ message: breakpointSaveFailure });
    return;
  }
  const draftMarkup = draft.draftMarkup ?? (!draft.fixture && !draft.linear);
  let remaining: string;
  try {
    remaining = sliceDraftAfterFinalChars(draft.text, bp.skipChars, draftMarkup);
  } catch {
    publish({ breakpoint: null });
    return;
  }
  const { issue, count } = inspectText(remaining);
  if (!remaining || issue || !count) {
    publish({ breakpoint: null, message: '当前草稿已全部写入或剩余文本为空。' });
    return;
  }
  const nextDraft: Draft = {
    ...draft,
    text: remaining,
    fixture: false,
    revision: crypto.randomUUID(),
  };
  try {
    await persistTrimmedDraft(nextDraft, expected);
  } catch {
    publish({ message: breakpointSaveFailure });
    return;
  }

  if (checked && view.phase === 'ready' && checked.binding.tabId === bp.tabId &&
      checked.binding.fileId === bp.fileId && checked.binding.documentTab === bp.documentTab) {
    try {
      const plan = compileText(nextDraft.text, {
        fixture: false,
        linear: nextDraft.linear,
        seed: nextDraft.seed,
        draftMarkup: nextDraft.draftMarkup ?? !nextDraft.linear,
        revisionLevel: view.revisionLevel,
      });
      checked = {
        ...checked,
        plan,
        source: { ...expected, draftRevision: nextDraft.revision, draftText: nextDraft.text },
      };
      const plannedBackspaces = plan.steps.filter((step) => step.kind === 'backspace').length;
      publish({
        phase: 'ready',
        checkedTabId: checked.binding.tabId,
        checkedRevision: nextDraft.revision,
        total: plan.steps.length,
        plannedBackspaces,
        breakpoint: null,
        message: `已跳过前 ${bp.skipChars} 字（剩余 ${plan.text.length} 字 / ${plan.steps.length} 步），保持当前光标就绪，可直接点击「开始写入」。`,
      });
      return;
    } catch {
      // Fall through to idle re-check if recompile failed.
    }
  }

  checked = undefined;
  publish({
    phase: 'idle',
    checkedTabId: null,
    checkedRevision: null,
    total: 0,
    plannedBackspaces: 0,
    breakpoint: null,
    message: `已跳过前 ${bp.skipChars} 字（剩余 ${remaining.length} 字）。请点击「检查光标位置」确认后开始写入。`,
  });
}

async function startFromBreakpoint({
  tabId, preferencesReviewed, draftRevision, skipChars,
}: Extract<PanelAction, { action: 'startFromBreakpoint' }>) {
  if (run || returning || readingContext || view.phase === 'checking') return;
  const bp = view.breakpoint;
  const target = checked;
  if (!target || view.phase !== 'ready' || !bp) return;
  if (draftRevision !== draft.revision || draftRevision !== bp.draftRevision || skipChars !== bp.skipChars) {
    publish({ message: '断点已更改，请查看当前断点后重试。' });
    return;
  }
  if (bp.remainderAlreadyPresent) {
    publish({ message: REMAINDER_ALREADY_PRESENT_MESSAGE });
    return;
  }
  if (bp.cursorInMiddle) {
    publish({ message: CURSOR_IN_MIDDLE_MESSAGE });
    return;
  }
  if (bp.alreadyComplete || bp.skipChars <= 0) return;
  if (!preferencesReviewed) {
    checked = undefined;
    publish({ phase: 'idle', checkedTabId: null, checkedRevision: null, breakpoint: null, message: '文本或偏好确认已更改。请重新检查。' });
    return;
  }
  if (target.binding.tabId !== tabId || bp.tabId !== tabId) {
    publish({ message: '请选择刚通过检查的文档标签页，或在当前文档重新检查。' });
    return;
  }

  const draftMarkup = draft.draftMarkup ?? (!draft.fixture && !draft.linear);
  let remaining: string;
  try {
    remaining = sliceDraftAfterFinalChars(draft.text, bp.skipChars, draftMarkup);
  } catch {
    publish({ breakpoint: null });
    return;
  }
  const { issue, count } = inspectText(remaining);
  if (!remaining || issue || !count) {
    publish({ breakpoint: null, message: '当前草稿已全部写入或剩余文本为空。' });
    return;
  }

  const nextDraft: Draft = {
    ...draft,
    text: remaining,
    fixture: false,
    revision: crypto.randomUUID(),
  };
  let plan: TaskPlan;
  try {
    plan = compileText(nextDraft.text, {
      fixture: false,
      linear: nextDraft.linear,
      seed: nextDraft.seed,
      draftMarkup: nextDraft.draftMarkup ?? !nextDraft.linear,
      revisionLevel: view.revisionLevel,
    });
  } catch (error) {
    publish({ message: error instanceof Error ? error.message : '断点剩余文本编译失败。' });
    return;
  }

  try {
    const localStored = await chrome.storage.local.get([PANEL_DRAFT, PANEL_QUEUE]);
    if (checked !== target || view.breakpoint !== bp || view.phase !== 'ready' || run || returning ||
        readingContext || applyingBreakpointPromise) return;
    verifyTrimSource(target.source, localStored);
  } catch {
    publish({ message: breakpointSaveFailure });
    return;
  }

  const plannedBackspaces = plan.steps.filter((step) => step.kind === 'backspace').length;
  launchCheckedRun(
    { ...target, plan },
    nextDraft,
    async () => {
      try {
        await persistTrimmedDraft(nextDraft, target.source);
      } catch {
        throw new TypingError(breakpointSaveFailure, 'transport');
      }
    },
    { total: plan.steps.length, plannedBackspaces },
  );
}

async function clearStorage() {
  if (run || returning || readingContext || view.phase === 'checking') return;
  checked = undefined;
  draft = EMPTY_DRAFT;
  runCheckpoint = undefined;
  await Promise.all([
    chrome.storage.local.remove([PANEL_DRAFT, PANEL_QUEUE, RUN_CHECKPOINT]).catch(() => undefined),
    chrome.storage.session.remove([PANEL_DRAFT, PANEL_QUEUE]).catch(() => undefined),
  ]);
  publish({
    phase: 'idle',
    checkedTabId: null,
    checkedRevision: null,
    sent: 0,
    confirmed: 0,
    retries: 0,
    total: 0,
    plannedBackspaces: 0,
    accessibilityHelp: false,
    contextBefore: '',
    contextAfter: '',
    promptSnippet: '',
    breakpoint: null,
    message: '已清空本机保存的草稿、队列与断点记录。',
  });
}

async function returnToOriginalWindow() {
  if (!view.canReturn || run || returning || !returnRecord) return;
  const record = returnRecord;
  returning = true;
  publish();
  let message: string;
  try {
    const restored = await moveBack(record);
    returnRecord = undefined;
    message = restored ? '原标签页已移回原窗口。' : '原窗口或原标签页已不可用。';
  } catch {
    message = 'Chrome 暂时未能移回标签页，可以再试一次。';
  } finally {
    returning = false;
  }
  if (checked?.binding.tabId === record.tabId) checked = undefined;
  publish({ message, ...(view.phase === 'ready' && !checked ? { phase: 'idle', checkedTabId: null, checkedRevision: null } : {}) });
}

async function route(request: PanelAction): Promise<PanelState> {
  await ready;
  // Let a standalone trim finish updating its draft and check before handling queued requests.
  while (applyingBreakpointPromise) {
    try { await applyingBreakpointPromise; } catch { /* Process the request even if the trim failed. */ }
  }
  switch (request.action) {
    case 'edit': edit(request.draft); break;
    case 'readContext': await readContext(request.tabId); break;
    case 'check': await check(request.tabId, request.draft, request.preferencesReviewed); break;
    case 'start': start(request.tabId, request.draft, request.preferencesReviewed); break;
    case 'pause': run?.pause(); break;
    case 'resume': run?.resume(); break;
    case 'stop': run?.stop(); break;
    case 'return': await returnToOriginalWindow(); break;
    case 'applyBreakpoint':
      applyingBreakpointPromise = applyBreakpoint(request.tabId);
      try {
        await applyingBreakpointPromise;
      } finally {
        applyingBreakpointPromise = null;
      }
      break;
    case 'startFromBreakpoint': await startFromBreakpoint(request); break;
    case 'dismissBreakpoint': {
      if (request.clearChecked && !run) {
        checked = undefined;
        publish({
          phase: 'idle',
          checkedTabId: null,
          checkedRevision: null,
          total: 0,
          plannedBackspaces: 0,
          breakpoint: null,
          message: '已标记本题完成。可切换到下一题或清空草稿。',
        });
      } else {
        publish({ breakpoint: null });
      }
      break;
    }
    case 'clearStorage': await clearStorage(); break;
    case 'setPreferencesReviewed': {
      const reviewed = request.value === true;
      await chrome.storage.local.set({ [PREFERENCES_REVIEWED]: reviewed });
      const invalidateReady = !reviewed && (Boolean(checked) || view.phase === 'ready');
      if (invalidateReady) checked = undefined;
      publish({
        preferencesReviewed: reviewed,
        ...(invalidateReady ? {
          phase: 'idle',
          checkedTabId: null,
          checkedRevision: null,
          total: 0,
          plannedBackspaces: 0,
          message: 'Docs 偏好设置确认已取消。请核对后重新检查。',
        } : {}),
      });
      break;
    }
    case 'setPauseOnBlur':
      await chrome.storage.local.set({ [BLUR_SETTING]: request.value === true });
      publish({ pauseOnBlur: request.value === true });
      if (run && view.pauseOnBlur) {
        const task = run;
        const window = await chrome.windows.get(task.windowId).catch(() => null);
        if (window && !window.focused && !task.moving && !task.focusing && run === task) task.interrupt(windowBlurred());
      }
      break;
    case 'setRhythmSettings': {
      if (run) break;
      const next = normalizeRhythmSettings({
        engine: view.rhythmEngine,
        targetWpm: view.rhythmTargetWpm,
        taskMode: view.rhythmTaskMode,
        revisionLevel: view.revisionLevel,
        ...request.settings,
      });
      const revisionChanged = next.revisionLevel !== view.revisionLevel;
      const invalidateReady = revisionChanged && (Boolean(checked) || view.phase === 'ready');
      if (revisionChanged) checked = undefined;
      await chrome.storage.local.set({ [RHYTHM_SETTING]: next });
      publish({
        rhythmEngine: next.engine,
        rhythmTargetWpm: next.targetWpm,
        rhythmTaskMode: next.taskMode,
        revisionLevel: next.revisionLevel,
        activeRhythmEngine: null,
        rhythmFallbackReason: null,
        rhythmLatencyMs: null,
        ...(invalidateReady ? {
          phase: 'idle',
          checkedTabId: null,
          checkedRevision: null,
          total: 0,
          plannedBackspaces: 0,
          message: '修订强度已更改。请重新检查正文和光标。',
        } : {}),
      });
      break;
    }
  }
  return view;
}

chrome.runtime.onMessage.addListener((request, sender, respond) => {
  if (request?.type !== 'panel' || sender.id !== chrome.runtime.id || sender.url !== chrome.runtime.getURL('sidepanel.html')) return;
  void route(request).then(respond, () => respond({ ...view, message: 'Chrome 未能完成当前操作。' }));
  return true;
});

function invalidateCheck(tabId: number, reason: TypingError) {
  if (checked?.binding.tabId !== tabId) return;
  checked = undefined;
  publish({
    phase: 'blocked',
    checkedTabId: null,
    checkedRevision: null,
    contextBefore: '',
    contextAfter: '',
    promptSnippet: '',
    breakpoint: null,
    message: reason.message,
  });
}

function docLocationUpdated(tabId: number, url: string, event: string) {
  if (run?.tabId === tabId) run.locationChanged(url, event);
  if (checked?.binding.tabId !== tabId) return;
  const doc = docsLocation(url);
  if (doc?.fileId === checked.binding.fileId && doc.documentTab !== checked.binding.documentTab) {
    invalidateCheck(tabId, changedDocumentTab);
  }
}

chrome.webNavigation.onBeforeNavigate.addListener((event) => {
  const { tabId, frameId, url } = event;
  if (frameId !== 0 || (run?.tabId !== tabId && checked?.binding.tabId !== tabId && checkingTabId !== tabId)) return;
  pendingNavigation.set(tabId, url);
  if (run?.tabId === tabId) run.browserLoading('顶层导航开始', docsLocation(url)?.fileId ?? '目标不是 Docs 编辑页');
});

chrome.webNavigation.onCommitted.addListener(({ tabId, frameId, documentId, url }) => {
  if (frameId !== 0) return;
  pendingNavigation.delete(tabId);
  if (run?.tabId === tabId) run.browserCommitted(documentId, url);
  if (checked?.binding.tabId === tabId && documentId !== checked.binding.documentId) invalidateCheck(tabId, navigated);
});

chrome.webNavigation.onErrorOccurred.addListener(({ tabId, frameId, url, documentId, error }) => {
  if (frameId !== 0) return;
  if (pendingNavigation.get(tabId) === url) pendingNavigation.delete(tabId);
  if (run?.tabId === tabId) run.record('顶层导航中止', `${error} · ${documentId}`);
});

chrome.webNavigation.onHistoryStateUpdated.addListener(({ tabId, frameId, url }) => {
  if (frameId === 0) docLocationUpdated(tabId, url, 'Docs 分頁地址变化');
});

chrome.tabs.onUpdated.addListener((tabId, change, tab) => {
  const task = run?.tabId === tabId ? run : undefined;
  if (change.status === 'loading') task?.browserLoading('Chrome 标签开始加载', tab.pendingUrl ? '有待加载地址' : '无待加载地址');
  if (change.status === 'complete') task?.record('Chrome 标签加载完成');
  if (change.url !== undefined) docLocationUpdated(tabId, change.url, 'Chrome 标签地址变化');
  if (task && (change.discarded || change.frozen)) {
    task.interrupt(new TypingError('文档页面已被 Chrome 隐藏或冻结。', 'environment'));
  }
});

chrome.tabs.onActivated.addListener(({ tabId, windowId }) => {
  if (run && !run.moving && run.windowId === windowId && run.tabId !== tabId) {
    run.interrupt(new TypingError('独立窗口已切到其他标签页。切回文档后可以继续核对。', 'environment'));
  }
});

chrome.tabs.onDetached.addListener((tabId) => {
  if (run?.tabId === tabId && !run.moving) run.interrupt(navigated);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  pendingNavigation.delete(tabId);
  if (run?.tabId === tabId) run.interrupt(new TypingError('原文档标签页已关闭。', 'binding'));
  if (checked?.binding.tabId === tabId) {
    checked = undefined;
    publish({
      phase: 'idle',
      checkedTabId: null,
      checkedRevision: null,
      contextBefore: '',
      contextAfter: '',
      promptSnippet: '',
      breakpoint: null,
      message: '通过检查的标签页已关闭。',
    });
  }
  if (returnRecord?.tabId === tabId) {
    returnRecord = undefined;
    publish();
  }
});

chrome.windows.onRemoved.addListener((windowId) => {
  if (run?.windowId === windowId && !run.moving) run.interrupt(new TypingError('独立文档窗口已关闭。', 'binding'));
  if (returnRecord?.originalWindowId === windowId) {
    returnRecord = undefined;
    publish();
  }
});

chrome.windows.onBoundsChanged.addListener((window) => {
  if (run && run.windowId === window.id && window.state === 'minimized') {
    run.interrupt(new TypingError('文档窗口已最小化。还原窗口后可以继续核对。', 'environment'));
  }
});

function windowBlurred() { return new TypingError('文档窗口失焦。切回窗口后可以继续核对。', 'environment'); }

chrome.windows.onFocusChanged.addListener((windowId) => {
  if (run && !run.moving && !run.focusing && view.pauseOnBlur && windowId !== run.windowId) run.interrupt(windowBlurred());
});

chrome.debugger.onDetach.addListener((source) => {
  if (source.tabId === checkingTabId) checking?.markDetached();
  if (run?.tabId === source.tabId) run?.debuggerDetached();
});
