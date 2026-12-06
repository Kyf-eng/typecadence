import { DebuggerSession } from './debugger.ts';
import { extractCursorContext } from './queue.ts';
import { HeuristicRhythmProvider, PlanRhythmProvider } from './rhythm.ts';
import type { RhythmProvider } from './rhythm.ts';
import { OffscreenOnnxRhythmProvider } from './rhythm-offscreen.ts';
import { moveBack, TypingRun } from './runner.ts';
import type { CheckedTarget } from './runner.ts';
import {
  changedDocumentTab,
  DEFAULT_RHYTHM_SETTINGS,
  docsLocation,
  EMPTY_DRAFT,
  navigated,
  normalizeRhythmSettings,
  PANEL_DRAFT,
  PANEL_STATE,
  PREFERENCES_REVIEWED,
  TypingError,
} from './shared.ts';
import type { Binding, Draft, PanelAction, PanelState, RhythmSettings, WindowReturn } from './shared.ts';
import { readTarget, retryEvidence, samePage, withDeadline } from './target.ts';
import { anchorAt, compileText, inspectText } from './trajectory.ts';
import type { Anchor, TaskPlan } from './trajectory.ts';

const RETURN_RECORD = 'typingWindowReturn';
const DEBUG_TAB = 'typingDebugTab';
const BLUR_SETTING = 'typingPauseOnBlur';
const RHYTHM_SETTING = 'typingRhythmSettings';
const pendingNavigation = new Map<number, string>();
let checked: CheckedTarget | undefined;
let checking: DebuggerSession | undefined;
let checkingTabId: number | null = null;
let readingContext = false;
let draft = EMPTY_DRAFT;
let run: TypingRun | undefined;
let returnRecord: WindowReturn | undefined;
let returning = false;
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
  canResume: false, canReturn: false, accessibilityHelp: false,
  contextBefore: '', contextAfter: '', promptSnippet: '', preferencesReviewed: false,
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
  view = { ...next, canReturn: Boolean(returnRecord && !run && !returning && next.phase !== 'checking') };
  void chrome.storage.session.set({
    [PANEL_STATE]: view, [RETURN_RECORD]: returnRecord ?? null, [DEBUG_TAB]: run?.tabId ?? checkingTabId ?? null,
  }).catch(() => undefined);
}

async function restoreState() {
  const [local, session] = await Promise.all([
    chrome.storage.local.get([BLUR_SETTING, RHYTHM_SETTING, PREFERENCES_REVIEWED]),
    chrome.storage.session.get([PANEL_STATE, PANEL_DRAFT, RETURN_RECORD, DEBUG_TAB]),
  ]);
  draft = (session[PANEL_DRAFT] as Draft | undefined) ?? EMPTY_DRAFT;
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
    publish({ phase: 'stopped', message: '扩展会话已中断。请查看正文确认最后的输入，再重新检查。',
      sent: previous.sent, confirmed: previous.confirmed, retries: previous.retries ?? 0,
      total: previous.total, plannedBackspaces: previous.plannedBackspaces ?? 0,
      diagnostics: previous.diagnostics ?? [], pauseOnBlur, preferencesReviewed, ...contextFields, ...rhythmFields,
      activeRhythmEngine: previous.activeRhythmEngine ?? null,
      rhythmFallbackReason: previous.rhythmFallbackReason ?? null,
      rhythmLatencyMs: previous.rhythmLatencyMs ?? null });
  } else if (previous && ['complete', 'stopped', 'blocked'].includes(previous.phase)) {
    publish({ ...previous, retries: previous.retries ?? 0, plannedBackspaces: previous.plannedBackspaces ?? 0,
      pauseOnBlur, preferencesReviewed, ...contextFields, ...rhythmFields,
      activeRhythmEngine: previous.activeRhythmEngine ?? null,
      rhythmFallbackReason: previous.rhythmFallbackReason ?? null,
      rhythmLatencyMs: previous.rhythmLatencyMs ?? null });
  } else {
    publish({ pauseOnBlur, preferencesReviewed, ...contextFields, ...rhythmFields });
  }
}

function saveDraft(value: Draft) {
  draft = value;
  void chrome.storage.session.set({ [PANEL_DRAFT]: draft }).catch(() => undefined);
}

function sameDraft(left: Draft, right: Draft) {
  return left.revision === right.revision &&
    left.fixture === right.fixture &&
    left.linear === right.linear &&
    left.seed === right.seed &&
    left.draftMarkup === right.draftMarkup &&
    left.text === right.text;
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
      ...(clearStaleAnchor ? { contextBefore: '', contextAfter: '', promptSnippet: '' } : {}),
      message: '文本已更改。请重新检查正文和光标。',
    });
  }
}

async function readContext(tabId: number | null) {
  if (run || returning || readingContext || view.phase === 'checking') return;
  readingContext = true;
  checkingTabId = tabId;
  let failure: TypingError | undefined;
  let anchor: Anchor | undefined;
  let binding: Binding | undefined;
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
      message: failure?.message ?? '未能读回当前光标上下文。',
      accessibilityHelp: failure?.kind === 'evidence',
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
    checked.anchor.canvasPosition === anchor.canvasPosition,
  );
  if (!stillSameChecked) checked = undefined;
  publish({
    phase: stillSameChecked ? 'ready' : 'idle',
    ...(stillSameChecked ? {} : { checkedTabId: null, checkedRevision: null, total: 0, plannedBackspaces: 0 }),
    accessibilityHelp: false,
    contextBefore: ctx.contextBefore,
    contextAfter: ctx.contextAfter,
    promptSnippet: ctx.promptSnippet,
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
    canResume: false, contextBefore: '', contextAfter: '', promptSnippet: '',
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
    const navigationPending = () => pendingNavigation.has(tabId);
    const { binding } = await readTarget(tabId, { injectPageScript: true, allowHiddenBeforeFocus: true, navigationPending });
    checking = new DebuggerSession(tabId);
    publish();
    await checking.enable();
    const reader = checking;
    const sample = await retryEvidence(() => reader.read());
    const current = (await readTarget(tabId, { allowHiddenBeforeFocus: true, expected: binding, navigationPending })).binding;
    if (current.windowId !== binding.windowId || !samePage(binding, current)) throw navigated;
    checked = { binding, anchor: anchorAt(sample), plan };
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
    publish({ phase: 'idle', message: '检查期间文本已更改。请重新检查。' });
    return;
  }
  if (failure || !checked) {
    publish({
      phase: 'blocked',
      contextBefore: '',
      contextAfter: '',
      promptSnippet: '',
      message: failure?.message ?? '预检中断，请重新检查。',
      accessibilityHelp: failure?.kind === 'evidence',
    });
  } else {
    const ctx = extractCursorContext(checked.anchor.left, checked.anchor.right);
    const plannedBackspaces = checked.plan.steps.filter((step) => step.kind === 'backspace').length;
    const bsPct = checked.plan.text.length > 0
      ? Math.round((plannedBackspaces / checked.plan.text.length) * 1000) / 10
      : 0;
    const planSummary = plannedBackspaces > 0
      ? `（预计 ${checked.plan.steps.length} 步，含 ${plannedBackspaces} 次回删 · ${bsPct}%）`
      : `（共 ${checked.plan.steps.length} 步）`;
    publish({ phase: 'ready', message: `已确认当前正文和折叠光标${planSummary}。开始后会把这一个标签页移入独立窗口。`,
      checkedTabId: checked.binding.tabId, checkedRevision: input.revision, accessibilityHelp: false,
      contextBefore: ctx.contextBefore, contextAfter: ctx.contextAfter, promptSnippet: ctx.promptSnippet });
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

function start(tabId: number | null, input: Draft, preferencesReviewed: boolean) {
  if (!checked || run || returning || view.phase !== 'ready') return;
  if (!preferencesReviewed || !sameDraft(draft, input)) {
    checked = undefined;
    publish({ phase: 'idle', checkedTabId: null, checkedRevision: null, message: '文本或偏好确认已更改。请重新检查。' });
    return;
  }
  if (checked.binding.tabId !== tabId) {
    publish({ message: '请选择刚通过检查的文档标签页，或在当前文档重新检查。' });
    return;
  }
  const settings = normalizeRhythmSettings({
    engine: view.rhythmEngine,
    targetWpm: view.rhythmTargetWpm,
    taskMode: view.rhythmTaskMode,
    revisionLevel: view.revisionLevel,
  });
  let createdRun: TypingRun | undefined;
  const rhythm = buildRunRhythm(checked, settings, input.seed, () => createdRun);
  createdRun = new TypingRun({
    checked, existingWindow: returnRecord, pauseOnBlur: () => view.pauseOnBlur, publish,
    navigationPending: () => tabId !== null && pendingNavigation.has(tabId),
    rememberWindow: (record) => { returnRecord = record; publish(); },
    finished: () => { run = undefined; },
    rhythm,
  });
  run = createdRun;
  checked = undefined;
  publish({ activeRhythmEngine: null, rhythmFallbackReason: null, rhythmLatencyMs: null });
  run.start();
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
  switch (request.action) {
    case 'edit': edit(request.draft); break;
    case 'readContext': await readContext(request.tabId); break;
    case 'check': await check(request.tabId, request.draft, request.preferencesReviewed); break;
    case 'start': start(request.tabId, request.draft, request.preferencesReviewed); break;
    case 'pause': run?.pause(); break;
    case 'resume': run?.resume(); break;
    case 'stop': run?.stop(); break;
    case 'return': await returnToOriginalWindow(); break;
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
        if (window && !window.focused && !task.moving && run === task) task.interrupt(windowBlurred());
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
  if (run && !run.moving && view.pauseOnBlur && windowId !== run.windowId) run.interrupt(windowBlurred());
});

chrome.debugger.onDetach.addListener((source) => {
  if (source.tabId === checkingTabId) checking?.markDetached();
  if (run?.tabId === source.tabId) run?.debuggerDetached();
});
