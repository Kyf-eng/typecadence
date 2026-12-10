import { CANVAS_CARET_ERROR_MESSAGE, ChromeDebuggerClient, DebuggerSession } from './debugger.ts';
import type { CdpClient } from './debugger.ts';
import { enforceTimingConstraints, HeuristicRhythmProvider, PlanRhythmProvider } from './rhythm.ts';
import type { RhythmProvider, StepTiming } from './rhythm.ts';
import { changedDocumentTab, docsLocation, loadingDocument, navigated, TypingError } from './shared.ts';
import type { Binding, Diagnostic, PanelState, WindowReturn } from './shared.ts';
import { PageGuard, readTarget, retryEvidence, samePage, wait } from './target.ts';
import {
  batchLowWatermark,
  brailleBoundarySpaces,
  describeDifference,
  extractBatchActualSlice,
  isEquivalentBrailleChar,
  keyParameters,
  matchWindow,
  planBatchRecovery,
  sameCanvasPosition,
  sameTextPosition,
  splitBatches,
  verifyFinalConservation,
} from './trajectory.ts';
import type { Anchor, BodySnapshot, KeySpec, ReadWindow, Step, StepBatch, TaskPlan } from './trajectory.ts';

export interface BreakpointSource {
  draftRevision: string;
  draftText: string;
  queueItemId: string | null;
}

export interface CheckedTarget {
  binding: Binding;
  anchor: Anchor;
  plan: TaskPlan;
  source: BreakpointSource;
}

export interface TargetSnapshot {
  binding: Binding;
  focused: boolean;
}

export interface WindowPlacement {
  binding: Binding;
  moveRecord?: WindowReturn;
  originalWindowOpen: boolean;
}

export interface RunnerHost {
  readonly guarded: boolean;
  createCdpClient(tabId: number): CdpClient;
  readTarget(
    tabId: number,
    options: { allowHiddenBeforeFocus?: boolean; expected?: Binding; navigationPending?: () => boolean },
  ): Promise<TargetSnapshot>;
  armGuard(binding: Binding, onFault: (error: TypingError) => void): Promise<void>;
  closeGuard(): void;
  focusWindow?(options: {
    binding: Binding;
    requireFocus: boolean;
    navigationPending: () => boolean;
    signal?: AbortSignal;
  }): Promise<void>;
  moveToWindow(options: {
    binding: Binding;
    existingWindow?: WindowReturn;
    navigationPending: () => boolean;
    checkpoint: () => void;
    setMoving: (moving: boolean) => void;
  }): Promise<WindowPlacement | null>;
  moveBack(record: WindowReturn): Promise<boolean>;
}

export interface RunOptions {
  checked: CheckedTarget;
  existingWindow?: WindowReturn;
  pauseOnBlur: () => boolean;
  navigationPending: () => boolean;
  publish: (change: Partial<PanelState>) => void;
  rememberWindow: (record?: WindowReturn) => void;
  onOpened?: () => void | Promise<void>;
  onProgress?: (progress: { confirmed: number; confirmedText: string; total: number; done: boolean }) => void;
  finished: () => void;
  host?: RunnerHost;
  rhythm?: RhythmProvider;
}

interface PendingBatch {
  batch: StepBatch;
  lowWatermark: number;
  before: BodySnapshot;
  mayRetry: boolean;
  retried: boolean;
  partialDispatch: boolean;
  interrupted: boolean;
  retryVetoed: boolean;
}

interface TimelineEvent {
  offsetMs: number;
  phase: 'down' | 'up';
  stepIndex: number;
  keySpec: KeySpec;
}

interface UnconfirmedRead {
  snapshot: BodySnapshot | null;
  error?: TypingError;
}

const retryReadCount = 3;
const retryReadInterval = 250;
const runningMessage = '正在逐键输入，并读回正文。';
const manualPause = new TypingError('已暂停。继续前会重新核对原来的正文和光标。', 'environment');
const moved = new TypingError('文档标签页或窗口已改变，原编辑位置失效。', 'binding');
const interrupted = new TypingError('Chrome 调试器已断开。请回到文档后继续核对。', 'transport');

function sameSnapshot(first: BodySnapshot, current: BodySnapshot) {
  return current.editorNode === first.editorNode && current.text === first.text && current.caret === first.caret &&
    sameCanvasPosition(first.canvasPosition, current.canvasPosition, 2) &&
    current.brailleParagraphs === first.brailleParagraphs;
}

function codePointAtMismatch(text: string, index: number): string {
  if (index >= text.length) return 'EOF';
  const unit = text.charCodeAt(index);
  if (index > 0 && unit >= 0xDC00 && unit <= 0xDFFF) {
    const previous = text.charCodeAt(index - 1);
    if (previous >= 0xD800 && previous <= 0xDBFF) index--;
  }
  return `U+${text.codePointAt(index)!.toString(16).toUpperCase().padStart(4, '0')}`;
}

export class ExtensionRunnerHost implements RunnerHost {
  private readonly guard = new PageGuard();

  get guarded(): boolean {
    return this.guard.armed;
  }

  createCdpClient(tabId: number): CdpClient {
    return new ChromeDebuggerClient(tabId);
  }

  async readTarget(
    tabId: number,
    options: { allowHiddenBeforeFocus?: boolean; expected?: Binding; navigationPending?: () => boolean },
  ): Promise<TargetSnapshot> {
    const { binding, window } = await readTarget(tabId, options);
    return { binding, focused: Boolean(window.focused) };
  }

  async armGuard(binding: Binding, onFault: (error: TypingError) => void): Promise<void> {
    await this.guard.arm(binding, onFault);
  }

  closeGuard(): void {
    this.guard.close();
  }

  async focusWindow(options: {
    binding: Binding;
    requireFocus: boolean;
    navigationPending: () => boolean;
    signal?: AbortSignal;
  }): Promise<void> {
    const { binding, requireFocus, navigationPending, signal } = options;
    const current = await readTarget(binding.tabId, {
      expected: binding,
      allowHiddenBeforeFocus: true,
      allowMinimizedBeforeFocus: true,
      navigationPending,
    });
    if (current.binding.windowId !== binding.windowId || !samePage(binding, current.binding)) throw moved;

    const needsRestore = current.window.state === 'minimized';
    const needsFocus = needsRestore || !current.binding.page.visible || !current.window.focused;
    if (!needsFocus) return;
    signal?.throwIfAborted();

    await chrome.windows.update(
      binding.windowId,
      needsRestore ? { state: 'normal', focused: true } : { focused: true },
    ).catch(() => undefined);

    const deadline = performance.now() + 1200;
    while (performance.now() < deadline) {
      signal?.throwIfAborted();
      const poll = await readTarget(binding.tabId, {
        expected: binding,
        allowHiddenBeforeFocus: true,
        allowMinimizedBeforeFocus: true,
        navigationPending,
      });
      if (poll.binding.windowId !== binding.windowId || !samePage(binding, poll.binding)) throw moved;
      if (poll.window.state !== 'minimized' && poll.binding.page.visible && (!requireFocus || poll.window.focused)) {
        await wait(80, signal);
        return;
      }
      await wait(60, signal);
    }

    throw new TypingError(
      requireFocus ? '文档窗口已失焦。切回窗口后可以继续核对。' : '文档页面当前隐藏。切回文档窗口后可以继续核对。',
      'environment',
    );
  }

  async moveToWindow(options: {
    binding: Binding;
    existingWindow?: WindowReturn;
    navigationPending: () => boolean;
    checkpoint: () => void;
    setMoving: (moving: boolean) => void;
  }): Promise<WindowPlacement | null> {
    // The source window can be occluded before a user starts. The new window must be visible before arming the guard.
    const { binding: initialBinding, existingWindow, navigationPending, checkpoint, setMoving } = options;
    const { binding, tab, window } = await readTarget(initialBinding.tabId, {
      allowHiddenBeforeFocus: true,
      expected: initialBinding,
      navigationPending,
    });
    checkpoint();
    if (binding.windowId !== initialBinding.windowId || !samePage(initialBinding, binding)) throw moved;
    if (existingWindow?.tabId === initialBinding.tabId && existingWindow.windowId === initialBinding.windowId) {
      return null;
    }

    setMoving(true);
    try {
      const fromFullscreen = window.state === 'fullscreen';
      const width = fromFullscreen
        ? Math.max(960, Math.min(1440, Math.round((window.width ?? 1280) * 0.88)))
        : window.width;
      const height = fromFullscreen
        ? Math.max(700, Math.min(1000, Math.round((window.height ?? 840) * 0.86)))
        : window.height;
      // Carry over the viewport size so a lower-page caret stays in view after moving the tab.
      const created = await chrome.windows.create({
        tabId: initialBinding.tabId,
        type: 'normal',
        ...(fromFullscreen ? { state: 'normal' as const } : {}),
        focused: true,
        width,
        height,
      });
      if (created?.id === undefined) throw new TypingError('未能创建独立文档窗口。', 'transport');
      if (fromFullscreen && created.state === 'fullscreen') {
        await chrome.windows.update(created.id, { state: 'normal', focused: true }).catch(() => undefined);
      }
      const moveRecord: WindowReturn = {
        tabId: initialBinding.tabId,
        windowId: created.id,
        originalWindowId: binding.windowId,
        index: tab.index,
        pinned: tab.pinned,
        groupId: tab.groupId,
      };
      const originalStillOpen = await chrome.windows.get(binding.windowId).catch(() => null);
      return {
        binding: { ...binding, windowId: created.id },
        moveRecord,
        originalWindowOpen: Boolean(originalStillOpen),
      };
    } catch (error) {
      setMoving(false);
      throw error;
    }
  }

  async moveBack(record: WindowReturn): Promise<boolean> {
    return moveBack(record);
  }
}

export class TypingRun {
  private readonly options: RunOptions;
  private readonly host: RunnerHost;
  private readonly rhythm: RhythmProvider;
  private timings?: readonly StepTiming[];
  private binding: Binding;
  private anchor: Anchor;
  private readonly plan: TaskPlan;
  private canvasPosition?: string;
  private readWindow: ReadWindow;
  private usedCroppedReadback = false;
  private readonly reader: DebuggerSession;
  private controller = new AbortController();
  private moveRecord?: WindowReturn;
  private active = false;
  private stopRequested = false;
  private opened = false;
  private placed = false;
  private invalid = false;
  private pending?: PendingBatch;
  private sent = 0;
  private confirmed = 0;
  private retries = 0;
  private fault?: TypingError;
  private stage: Diagnostic['stage'] = '准备';
  private diagnostics: Diagnostic[] = [];
  moving = false;
  focusing = false;

  constructor(options: RunOptions) {
    this.options = options;
    this.host = options.host ?? new ExtensionRunnerHost();
    this.binding = options.checked.binding;
    this.anchor = options.checked.anchor;
    this.plan = options.checked.plan;
    this.rhythm = options.rhythm ?? (this.plan.fixture ? new PlanRhythmProvider() : new HeuristicRhythmProvider());
    verifyFinalConservation(this.plan, this.anchor);
    this.canvasPosition = this.anchor.canvasPosition;
    this.readWindow = { start: 0, end: this.anchor.left.length + this.anchor.right.length };
    this.reader = new DebuggerSession(this.host.createCdpClient(this.binding.tabId), () => this.handleDebuggerDetached());
  }

  get tabId() { return this.binding.tabId; }
  get windowId() { return this.binding.windowId; }

  start() { this.launch(); }
  resume() { this.launch(); }
  pause() { this.interrupt(manualPause); }

  stop() {
    if (this.stopRequested) return;
    this.stopRequested = true;
    this.controller.abort();
    this.options.publish({ phase: 'stopping', message: '正在停止并释放文档保护。', canResume: false });
    if (!this.active) void this.end('stopped', this.stopMessage());
  }

  interrupt(error: TypingError) {
    if (this.stopRequested) return;
    if (error.kind === 'binding') {
      this.invalid = true;
      if (this.pending) {
        this.pending.mayRetry = false;
        this.pending.partialDispatch = false;
        this.pending.interrupted = false;
        this.pending.retryVetoed = true;
      }
    } else if (this.active && this.pending && !this.pending.retried && !this.pending.retryVetoed) {
      this.pending.interrupted = true;
    }
    if (!this.active) {
      if (this.invalid) {
        void this.reader.detach().catch(() => undefined);
        this.publishPause(error);
      }
      return;
    }
    if (!this.fault || error.kind === 'binding' || (this.fault.kind === 'loading' && error.kind !== 'loading')) {
      this.fault = error;
    }
    this.controller.abort();
    this.options.publish({ phase: error.kind === 'loading' ? 'loading' : 'pausing', message: this.fault.message, canResume: false });
  }

  browserLoading(event: string, detail?: string) {
    this.record(event, detail);
    if (this.active && !this.controller.signal.aborted && !this.waitingForLoad) this.interrupt(loadingDocument);
  }

  browserCommitted(documentId: string, url: string) {
    this.record('顶层导航提交', `${documentId} · ${docsLocation(url)?.fileId ?? '离开 Docs'}`);
    if (documentId !== this.binding.documentId) this.interrupt(navigated);
  }

  locationChanged(url: string, event: string) {
    const doc = docsLocation(url);
    if (!doc || doc.fileId !== this.binding.fileId) return;
    if (doc.documentTab !== this.binding.documentTab) {
      this.record(event, `新分頁 ${doc.documentTab}`);
      this.interrupt(changedDocumentTab);
    }
  }

  record(event: string, detail?: string) {
    const page = this.canvasPosition && Number(this.canvasPosition.split(':')[0]) + 1;
    const entry: Diagnostic = { time: new Date().toISOString(), event, stage: this.stage,
      sent: this.sent, confirmed: this.confirmed, retries: this.retries, guarded: this.host.guarded, fileId: this.binding.fileId,
      documentTab: this.binding.documentTab, documentId: this.binding.documentId,
      page: page || undefined, detail };
    this.diagnostics = [...this.diagnostics.slice(-59), entry];
    this.options.publish({ diagnostics: this.diagnostics });
  }

  private handleDebuggerDetached() {
    this.host.closeGuard();
    if (!this.active && !this.stopRequested && !this.invalid) this.publishPause(interrupted);
    else this.interrupt(interrupted);
  }

  debuggerDetached() {
    if (!this.reader.attached) return;
    this.reader.markDetached();
    this.handleDebuggerDetached();
  }

  private launch() {
    if (this.active || this.stopRequested || this.invalid) return;
    this.active = true;
    this.fault = undefined;
    this.controller = new AbortController();
    this.options.publish({ phase: 'starting', accessibilityHelp: false, canResume: false,
      message: this.placed ? '正在重新核对正文和光标。' : '正在绑定原标签页并检查插入位置。' });
    void this.perform();
  }

  private reportProgress(done = false) {
    const confirmedText = this.confirmed > 0
      ? (this.plan.steps[this.confirmed - 1]?.after ?? this.plan.text)
      : '';
    this.options.onProgress?.({
      confirmed: this.confirmed,
      confirmedText,
      total: this.plan.steps.length,
      done,
    });
  }

  private async perform() {
    let shouldFocusWindow = true;
    try {
      for (;;) {
        try {
          await this.advance(shouldFocusWindow);
          break;
        } catch (problem) {
          if ((this.fault ?? problem) !== loadingDocument || this.stopRequested || this.invalid) throw problem;
          if (this.pending && !this.pending.retried) this.pending.interrupted = true;
          shouldFocusWindow = false;
          this.record('暂停等待加载');
          this.host.closeGuard();
          this.fault = undefined;
          this.controller = new AbortController();
          this.waitingForLoad = true;
          this.options.publish({ phase: 'loading', message: loadingDocument.message, canResume: false });
          try {
            await this.reader.relaxFocus().catch(() => this.reader.detach().catch(() => undefined));
            await this.waitForLoad();
            this.record('加载结束，重新核对原绑定');
          } finally {
            this.waitingForLoad = false;
          }
        }
      }
      this.reportProgress(true);
      this.record('正文最终核对通过', this.usedCroppedReadback ? '包含唯一重叠的局部读回' : '正文完整读回');
      await this.end('complete', this.usedCroppedReadback
        ? '逐键核对已完成。部分正文通过相邻可读片段的唯一重叠确认。'
        : '已确认完整新增正文，原插入位置两侧的文本已核对。');
    } catch (problem) {
      const error = this.fault ?? (problem instanceof TypingError ? problem : new TypingError('Chrome 操作中断。', 'transport'));
      if (!this.stopRequested) this.record('任务中断', error.message);
      this.host.closeGuard();
      if (!this.opened) {
        await this.reader.detach().catch(() => undefined);
        if (this.moveRecord) await this.rollback(this.moveRecord);
        if (this.stopRequested) await this.end('stopped', this.stopMessage());
        else await this.end('blocked', error.message, error.accessibilityHelp);
      } else {
        if (error.kind === 'binding') this.invalid = true;
        await this.reader.detach().catch(() => undefined);
        this.active = false;
        if (this.stopRequested) await this.end('stopped', this.stopMessage());
        else this.publishPause(this.fault ?? error);
      }
    }
  }

  private waitingForLoad = false;

  private async waitForLoad() {
    const end = performance.now() + 10_000;
    while (performance.now() < end) {
      await wait(180, this.controller.signal);
      try {
        await this.verifyPage(false, true);
        return;
      } catch (problem) {
        if (!(problem instanceof TypingError) || !['loading', 'evidence'].includes(problem.kind)) throw problem;
      }
    }
    throw new TypingError('页面加载或读回仍未稳定。稳定后可继续核对。', 'environment');
  }

  private async advance(shouldFocusWindow = true) {
    const resuming = this.opened;
    this.stage = this.pending ? '确认中' : this.opened ? '派发前' : '准备';
    if (!this.placed) {
      await this.moveToWindow();
      this.placed = true;
      this.record('绑定原文档与分頁');
    }
    if (shouldFocusWindow && this.host.focusWindow) {
      this.focusing = true;
      try {
        await this.host.focusWindow({
          binding: this.binding,
          requireFocus: this.options.pauseOnBlur(),
          navigationPending: this.options.navigationPending,
          signal: this.controller.signal,
        });
      } finally {
        this.focusing = false;
      }
    }
    await this.verifyPage(false, !this.options.pauseOnBlur());
    await this.host.armGuard(this.binding, (error) => this.interrupt(error));
    this.checkpoint();
    await this.reader.enable();
    this.checkpoint();

    if (!this.timings) {
      this.timings = await this.rhythm.predictTimings(this.plan.steps);
    }
    this.checkpoint();

    if (this.pending) {
      await this.confirm(this.pending, resuming && shouldFocusWindow);
    } else {
      const readInitialBody = () => this.verifyBody(this.plan.steps[this.confirmed]?.before ?? this.plan.text);
      let resynced = false;
      await retryEvidence(async () => {
        try {
          return await readInitialBody();
        } catch (error) {
          if (resuming && shouldFocusWindow && !resynced && error instanceof TypingError && error.kind === 'evidence') {
            resynced = true;
            await this.reader.resyncFocus().catch(() => undefined);
            this.record('重新同步编辑器焦点与无障碍树');
          }
          throw error;
        }
      }, this.controller.signal);
    }
    this.checkpoint();
    if (!this.opened) {
      await this.options.onOpened?.();
      this.opened = true;
      this.checkpoint();
    }
    this.options.publish({ phase: 'running', message: runningMessage });

    let lastKeyDownTime: number | undefined;
    const batches = splitBatches(
      this.plan.steps.slice(this.confirmed),
      this.timings.slice(this.confirmed),
      8,
      this.confirmed,
    );

    for (const batch of batches) {
      this.stage = '派发前';
      const firstTiming = batch.timings[0]!;
      const initialWait = lastKeyDownTime === undefined
        ? firstTiming.ikiMs
        : Math.max(0, firstTiming.ikiMs - (performance.now() - lastKeyDownTime));
      if (initialWait > 0) {
        await wait(initialWait, this.controller.signal);
      }
      const before = await retryEvidence(() => this.verifyBody(batch.before), this.controller.signal);
      const lowWatermark = batchLowWatermark(this.anchor, batch.before, batch.steps);
      const pending: PendingBatch = {
        batch,
        lowWatermark,
        before,
        mayRetry: false,
        retried: false,
        partialDispatch: false,
        interrupted: false,
        retryVetoed: false,
      };
      this.pending = pending;
      this.stage = '确认中';

      let initiatedCount = 0;
      let acknowledgedCount = 0;
      let dispatchLastKeyDownAt: number;
      try {
        dispatchLastKeyDownAt = await this.dispatchBatchSteps(
          batch.steps,
          batch.timings,
          () => {
            acknowledgedCount++;
            this.sent++;
            this.options.publish({ sent: this.sent });
          },
          (count) => {
            initiatedCount = count;
          },
        );
      } catch (error) {
        const disconnected = !this.reader.attached || (error instanceof TypingError && error.kind === 'transport');
        const effectiveCount = disconnected ? Math.min(initiatedCount, acknowledgedCount) : initiatedCount;
        if (effectiveCount === 0) {
          this.pending = undefined;
        } else if (effectiveCount < batch.steps.length) {
          const partialSteps = batch.steps.slice(0, effectiveCount);
          const partialTimings = batch.timings.slice(0, effectiveCount);
          pending.batch = {
            startIndex: batch.startIndex,
            endIndex: batch.startIndex + effectiveCount,
            steps: partialSteps,
            timings: partialTimings,
            before: batch.before,
            after: partialSteps.at(-1)!.after,
          };
          pending.lowWatermark = batchLowWatermark(this.anchor, batch.before, partialSteps);
          pending.mayRetry = !pending.retried;
          pending.partialDispatch = true;
          pending.interrupted = true;
        } else {
          pending.mayRetry = !pending.retried;
          pending.partialDispatch = true;
          pending.interrupted = true;
        }
        throw error;
      }

      lastKeyDownTime = dispatchLastKeyDownAt;
      pending.mayRetry = true;
      this.checkpoint();
      await this.confirm(pending, false);
    }
    this.stage = '完成核对';
    await wait(180, this.controller.signal);
    await retryEvidence(() => this.verifyBody(this.plan.text), this.controller.signal);
  }

  private async dispatchBatchSteps(
    steps: readonly Step[],
    timings: readonly StepTiming[],
    onKeyDownAck?: (stepIndex: number) => void,
    onKeyDownInitiated?: (initiatedCount: number) => void,
  ): Promise<number> {
    if (steps.length === 0) return performance.now();
    const safeTimings = enforceTimingConstraints(steps, timings);
    const events: TimelineEvent[] = [];
    let downOffset = 0;

    for (let j = 0; j < steps.length; j++) {
      if (j > 0) downOffset += safeTimings[j]!.ikiMs;
      const keySpec = keyParameters(steps[j]!);
      events.push({ offsetMs: downOffset, phase: 'down', stepIndex: j, keySpec });
      events.push({ offsetMs: downOffset + safeTimings[j]!.dwellMs, phase: 'up', stepIndex: j, keySpec });
    }

    events.sort((a, b) => {
      if (a.offsetMs !== b.offsetMs) return a.offsetMs - b.offsetMs;
      if (a.phase !== b.phase) return a.phase === 'up' ? -1 : 1;
      return a.stepIndex - b.stepIndex;
    });

    const baseTime = performance.now();
    let lastKeyDownAt = baseTime;
    const inFlight: Promise<void>[] = [];
    let sendError: unknown;
    let initiatedCount = 0;

    try {
      for (const event of events) {
        this.checkpoint();
        if (sendError !== undefined) throw sendError;
        const remaining = baseTime + event.offsetMs - performance.now();
        if (remaining > 0) {
          await wait(remaining, this.controller.signal);
        }
        this.checkpoint();
        if (sendError !== undefined) throw sendError;

        if (event.phase === 'down') {
          initiatedCount = Math.max(initiatedCount, event.stepIndex + 1);
          onKeyDownInitiated?.(initiatedCount);
          lastKeyDownAt = performance.now();
          const promise = this.reader.dispatchKeyDown(event.keySpec).then(
            () => {
              onKeyDownAck?.(event.stepIndex);
            },
            (error) => {
              if (sendError === undefined) sendError = error;
            },
          );
          inFlight.push(promise);
        } else {
          const promise = this.reader.dispatchKeyUp(event.keySpec).catch((error) => {
            if (sendError === undefined) sendError = error;
          });
          inFlight.push(promise);
        }
      }

      await Promise.all(inFlight);
      if (sendError !== undefined) throw sendError;
      return lastKeyDownAt;
    } catch (error) {
      await Promise.allSettled(inFlight);
      if (this.reader.attached) {
        await this.reader.releaseHeldKeys().catch(() => undefined);
      }
      throw error;
    }
  }

  private async moveToWindow() {
    try {
      const placement = await this.host.moveToWindow({
        binding: this.binding,
        existingWindow: this.options.existingWindow,
        navigationPending: this.options.navigationPending,
        checkpoint: () => this.checkpoint(),
        setMoving: (moving) => { this.moving = moving; },
      });
      if (!placement) return;
      this.moveRecord = placement.moveRecord;
      this.binding = placement.binding;
      this.options.rememberWindow(placement.originalWindowOpen ? placement.moveRecord : undefined);
    } finally {
      this.moving = false;
    }
  }

  private async rollback(record: WindowReturn) {
    this.moving = true;
    try {
      if (await this.host.moveBack(record)) this.options.rememberWindow();
    } catch {
      // Preserve the recorded return location if Chrome could not restore it yet.
    } finally {
      this.moving = false;
    }
  }

  private checkpoint() { this.controller.signal.throwIfAborted(); }

  private async verifyPage(requireGuard = true, allowUnfocused = false) {
    this.checkpoint();
    const { binding, focused } = await this.host.readTarget(this.tabId, {
      expected: this.binding,
      navigationPending: this.options.navigationPending,
    });
    this.checkpoint();
    if (binding.windowId !== this.windowId || !samePage(this.binding, binding) || (requireGuard && !binding.page.guarded)) throw moved;
    if (!allowUnfocused && this.options.pauseOnBlur() && !focused) {
      throw new TypingError('文档窗口已失焦。切回窗口后可以继续核对。', 'environment');
    }
  }

  private async verifyBody(inserted: string) {
    await this.verifyPage();
    const current = await this.reader.read();
    await this.verifyPage();
    const range = matchWindow(current, this.anchor, inserted, this.readWindow);
    if (!range) {
      throw new TypingError(describeDifference(current, this.anchor, inserted) ??
        '正文读回不足，或光标及相邻正文与预期不同。需要可唯一核对的相邻正文。', 'evidence', { accessibilityHelp: false });
    }
    if (!sameCanvasPosition(this.canvasPosition, current.canvasPosition, 2)) {
      throw new TypingError('光标的页面位置与确认时不同。请回到原插入位置。', 'evidence', { accessibilityHelp: false });
    }
    this.rememberRead(range, inserted);
    return current;
  }

  private rememberRead(range: ReadWindow, inserted: string) {
    this.readWindow = range;
    if (range.start !== 0 || range.end !== this.anchor.left.length + inserted.length + this.anchor.right.length) {
      if (!this.usedCroppedReadback) this.record('读回裁剪，重叠唯一', `范围 ${range.start}–${range.end}`);
      this.usedCroppedReadback = true;
    }
  }

  private buildRecoverySteps(
    stableInsertedPrefix: string,
    extraActual: string,
    backspaces: number,
    text: string,
    expectedAfter: string,
  ): Step[] {
    let inserted = stableInsertedPrefix + extraActual;
    const steps: Step[] = [];

    for (let i = 0; i < backspaces; i++) {
      if (!inserted || inserted.endsWith('\n')) {
        throw new TypingError('局部自愈回删边界越界，转入人工核对。', 'evidence', { accessibilityHelp: false });
      }
      const before = inserted;
      inserted = inserted.slice(0, -1);
      steps.push({
        kind: 'backspace',
        ikiMs: i === 0 ? 110 : 90,
        dwellMs: 48,
        source: 'typo-correction',
        before,
        after: inserted,
      });
    }

    for (let i = 0; i < text.length; i++) {
      const ch = text[i]!;
      const before = inserted;
      inserted += ch;
      if (ch === '\n') {
        steps.push({
          kind: 'enter',
          ikiMs: i === 0 && backspaces === 0 ? 140 : 120,
          dwellMs: 52,
          source: 'normal',
          before,
          after: inserted,
        });
      } else {
        steps.push({
          kind: 'character',
          character: ch,
          ikiMs: i === 0 ? (backspaces > 0 ? 145 : 120) : 95,
          dwellMs: 52,
          source: 'typo-correction',
          before,
          after: inserted,
        });
      }
    }

    if (inserted !== expectedAfter || steps.length === 0) {
      throw new TypingError('局部自愈终稿校验失败，转入人工核对。', 'evidence', { accessibilityHelp: false });
    }
    return steps;
  }

  private tryReconcilePartialPrefix(pending: PendingBatch, snapshot: BodySnapshot): boolean {
    if (pending.retryVetoed || pending.retried) return false;
    const { batch } = pending;
    for (let m = batch.steps.length - 1; m >= 1; m--) {
      const candidateInserted = batch.steps[m - 1]!.after;
      const candidateLow = batchLowWatermark(this.anchor, batch.before, batch.steps.slice(0, m));
      const range = matchWindow(snapshot, this.anchor, candidateInserted, this.readWindow, batch.before, candidateLow);
      if (!range) continue;
      const allowSameCanvasPosition = m === 0 || sameTextPosition(batch.before, candidateInserted);
      const visualCaretOk = allowSameCanvasPosition
        ? sameCanvasPosition(this.canvasPosition, snapshot.canvasPosition, 2)
        : (this.canvasPosition === undefined
            ? snapshot.canvasPosition === undefined
            : snapshot.canvasPosition !== undefined && snapshot.canvasPosition !== this.canvasPosition);
      if (!visualCaretOk) continue;

      const previousPage = this.canvasPosition?.split(':')[0];
      this.canvasPosition = snapshot.canvasPosition;
      this.pending = undefined;
      this.confirmed += m;
      this.sent = this.confirmed;
      this.rememberRead(range, candidateInserted);
      this.reportProgress(false);
      this.options.publish({ sent: this.sent, confirmed: this.confirmed, message: runningMessage });
      this.record('部分派发已对齐', `已确认 ${m} / ${batch.steps.length} 键`);
      if (previousPage !== snapshot.canvasPosition?.split(':')[0]) {
        this.record('正文光标跨页', `读回 ${snapshot.text.length} 字符`);
      }
      return true;
    }
    return false;
  }

  private async confirm(pending: PendingBatch, allowResync = false) {
    const unconfirmed = await this.pollConfirmation(pending, allowResync);
    if (!unconfirmed) return;
    if (!unconfirmed.snapshot || unconfirmed.error?.kind === 'conversion') {
      if (!unconfirmed.error?.transient) {
        pending.mayRetry = false;
        pending.partialDispatch = false;
        pending.interrupted = false;
        pending.retryVetoed = true;
      }
      throw this.confirmationError(pending, unconfirmed);
    }
    if (pending.retryVetoed || (!pending.mayRetry && !pending.partialDispatch && !pending.interrupted)) {
      throw this.confirmationError(pending, unconfirmed);
    }

    this.options.publish({ message: '上一批正文待核对。正在确认当前落地状态。' });
    let stableSnapshot: BodySnapshot | null = unconfirmed.snapshot;
    let stableReads = 0;
    let lastTransientError: UnconfirmedRead | undefined;
    for (let sample = 0; sample < retryReadCount; sample++) {
      await wait(retryReadInterval, this.controller.signal);
      const read = await this.readPending(pending, false);
      if (!read) {
        this.options.publish({ message: runningMessage });
        return;
      }
      if (!read.snapshot && read.error?.transient) {
        lastTransientError = read;
        stableSnapshot = null;
        stableReads = 0;
        continue;
      }
      if (!read.snapshot || read.error?.kind === 'conversion') {
        pending.mayRetry = false;
        pending.partialDispatch = false;
        pending.interrupted = false;
        pending.retryVetoed = true;
        throw this.confirmationError(pending, read);
      }
      if (pending.retryVetoed || (!pending.mayRetry && !pending.partialDispatch && !pending.interrupted)) {
        throw this.confirmationError(pending, read);
      }
      if (stableSnapshot && sameSnapshot(stableSnapshot, read.snapshot)) {
        stableReads++;
      } else {
        stableSnapshot = read.snapshot;
        stableReads = 0;
      }
    }
    if (stableSnapshot === null || stableReads < 1) {
      throw this.confirmationError(pending, stableSnapshot ? { snapshot: stableSnapshot } : (lastTransientError ?? unconfirmed));
    }

    if (pending.partialDispatch || pending.interrupted) {
      if (this.tryReconcilePartialPrefix(pending, stableSnapshot)) return;
      if (!pending.mayRetry || pending.retried || pending.retryVetoed) {
        pending.partialDispatch = false;
        pending.interrupted = false;
        throw this.confirmationError(pending, { snapshot: stableSnapshot });
      }
    }

    const { batch, lowWatermark } = pending;
    const extracted = extractBatchActualSlice(
      stableSnapshot,
      this.anchor,
      batch.before,
      lowWatermark,
      this.readWindow,
    );
    if (!extracted) {
      pending.mayRetry = false;
      pending.partialDispatch = false;
      pending.interrupted = false;
      pending.retryVetoed = true;
      throw this.confirmationError(pending, { snapshot: stableSnapshot });
    }

    const prefixLen = lowWatermark - this.anchor.left.length;
    const actualInserted = batch.before.slice(0, prefixLen) + extracted.actualSlice;
    const sameVisualPos = sameTextPosition(batch.before, actualInserted);
    const caretOk = this.canvasPosition === undefined
      ? stableSnapshot.canvasPosition === undefined
      : (sameVisualPos
          ? sameCanvasPosition(this.canvasPosition, stableSnapshot.canvasPosition, 2)
          : stableSnapshot.canvasPosition !== undefined && stableSnapshot.canvasPosition !== this.canvasPosition);
    if (!caretOk) {
      pending.mayRetry = false;
      pending.partialDispatch = false;
      pending.interrupted = false;
      pending.retryVetoed = true;
      throw new TypingError('光标的页面位置与确认时不同。请回到原插入位置。', 'evidence', { accessibilityHelp: false });
    }

    const expectedSlice = batch.after.slice(prefixLen);
    const beforeSlice = batch.before.slice(prefixLen);
    const nextStep = this.plan.steps[batch.endIndex];
    const nextChar = nextStep
      ? (nextStep.kind === 'character' ? nextStep.character : nextStep.kind === 'enter' ? '\n' : '\b')
      : undefined;
    const plan = planBatchRecovery({
      actualSlice: extracted.actualSlice,
      expectedSlice,
      beforeSlice,
      braille: stableSnapshot.brailleParagraphs === true,
      leftContext: this.anchor.left + batch.before.slice(0, prefixLen),
      liveRightChar: this.anchor.right[0],
      nextChar,
    });
    if (plan.kind === 'reconcile') {
      pending.mayRetry = false;
      pending.partialDispatch = false;
      pending.interrupted = false;
      pending.retryVetoed = true;
      throw this.confirmationError(pending, { snapshot: stableSnapshot });
    }

    const lcpLen = extracted.actualSlice.length - plan.backspaces;
    const recoverySteps = this.buildRecoverySteps(
      batch.before.slice(0, prefixLen) + expectedSlice.slice(0, lcpLen),
      extracted.actualSlice.slice(lcpLen),
      plan.backspaces,
      plan.text,
      batch.after,
    );

    this.checkpoint();
    pending.mayRetry = false;
    pending.partialDispatch = false;
    pending.interrupted = false;
    pending.retried = true;
    this.retries++;
    this.options.publish({ retries: this.retries, message: '已核对批内偏差。正在局部自愈并读回。' });
    this.record(
      '证实未落地，补发一次',
      batch.steps.length === 1
        ? `第 ${batch.startIndex + 1} 键`
        : `第 ${batch.startIndex + 1}-${batch.endIndex} 键`,
    );

    if (plan.kind === 'heal') {
      await wait(plan.reactionDelayMs, this.controller.signal);
    }
    await this.dispatchBatchSteps(
      recoverySteps,
      recoverySteps.map((step) => ({ ikiMs: step.ikiMs, dwellMs: step.dwellMs })),
    );

    const retryFailure = await this.pollConfirmation(pending, false);
    if (retryFailure) throw this.confirmationError(pending, retryFailure);
    this.options.publish({ message: runningMessage });
  }

  private async pollConfirmation(pending: PendingBatch, allowResync = false) {
    const until = performance.now() + 1500;
    let last: UnconfirmedRead | null;
    let resynced = false;
    let justResynced = false;
    do {
      justResynced = false;
      last = await this.readPending(pending, allowResync && !resynced, true);
      if (!last) return null;
      if (allowResync && !resynced && !last.snapshot && last.error?.kind === 'evidence') {
        resynced = true;
        justResynced = true;
        await this.reader.resyncFocus().catch(() => undefined);
        this.record('重新同步编辑器焦点与无障碍树');
      }
      await wait(85, this.controller.signal);
    } while (justResynced || performance.now() < until);
    return last;
  }

  private async readPending(
    pending: PendingBatch,
    allowUnreadable = false,
    allowScrollCaretGrace = false,
  ): Promise<UnconfirmedRead | null> {
    const { batch, lowWatermark } = pending;
    await this.verifyPage();
    let readError: TypingError | undefined;
    const current = await this.reader.read().catch((error: unknown) => {
      if (!(error instanceof TypingError) || (error.kind !== 'evidence' && error.kind !== 'conversion')) throw error;
      readError = error;
      return null;
    });
    await this.verifyPage();
    const allowSameCanvasPosition = sameTextPosition(batch.before, batch.after);
    const visualCaretMoved = this.canvasPosition === undefined
      ? current?.canvasPosition === undefined
      : current?.canvasPosition !== undefined && (allowSameCanvasPosition || current.canvasPosition !== this.canvasPosition);
    const range = current && matchWindow(current, this.anchor, batch.after, this.readWindow, batch.before, lowWatermark);
    if (current && visualCaretMoved && range) {
      const previousPage = this.canvasPosition?.split(':')[0];
      this.canvasPosition = current.canvasPosition;
      this.pending = undefined;
      this.confirmed += batch.steps.length;
      this.rememberRead(range, batch.after);
      this.reportProgress(false);
      this.options.publish({ confirmed: this.confirmed });
      if (pending.retried) {
        this.record(
          '补发键已确认',
          batch.steps.length === 1 ? `第 ${this.confirmed} 键` : `第 ${batch.startIndex + 1}-${batch.endIndex} 键`,
        );
      }
      if (previousPage !== current.canvasPosition?.split(':')[0]) {
        this.record('正文光标跨页', `读回 ${current.text.length} 字符`);
      }
      return null;
    }
    const transientUnreadable = !current && (
      readError?.transient === true ||
      (allowScrollCaretGrace && readError?.message === CANVAS_CARET_ERROR_MESSAGE)
    );
    if ((!current && !allowUnreadable && !transientUnreadable) || readError?.kind === 'conversion' ||
        (current && extractBatchActualSlice(current, this.anchor, batch.before, lowWatermark, this.readWindow) === undefined)) {
      pending.mayRetry = false;
      pending.partialDispatch = false;
      pending.interrupted = false;
      pending.retryVetoed = true;
    }
    return { snapshot: current, error: readError };
  }

  private recordMismatchDiagnostic(pending: PendingBatch, snapshot: BodySnapshot) {
    const { batch, lowWatermark } = pending;
    const expected = this.anchor.left + batch.after + this.anchor.right;
    const insertedFrom = this.anchor.left.length;
    const insertedTo = insertedFrom + batch.after.length;
    const braille = snapshot.brailleParagraphs === true;
    const bounds = braille ? brailleBoundarySpaces(expected, insertedFrom, insertedTo) : undefined;
    const extracted = extractBatchActualSlice(snapshot, this.anchor, batch.before, lowWatermark, this.readWindow);
    const uncropped = this.readWindow.start === 0 && (!braille ||
      this.readWindow.end === this.anchor.left.length + batch.before.length + this.anchor.right.length);
    const expectedStart = extracted?.docStart ?? (uncropped ? 0 : Math.max(0, Math.min(this.readWindow.start, expected.length)));
    let diffAt = -1;
    const limit = Math.min(snapshot.text.length, Math.max(0, expected.length - expectedStart));
    for (let i = 0; i < limit; i++) {
      if (!isEquivalentBrailleChar(snapshot.text[i], expected, expectedStart + i, insertedFrom, insertedTo, braille,
        bounds?.leftWsStart, bounds?.rightWsEnd)) {
        diffAt = i;
        break;
      }
    }
    const diffDetail = diffAt >= 0
      ? `diff@${diffAt}: ${codePointAtMismatch(snapshot.text, diffAt)} vs ${codePointAtMismatch(expected, expectedStart + diffAt)}`
      : snapshot.text.length !== expected.length - expectedStart
        ? `len ${snapshot.text.length} vs ${expected.length - expectedStart}`
        : 'windowMismatch';
    this.record(
      '核对失配详情',
      `editorNodeMatch=${snapshot.editorNode === this.anchor.editorNode} · braille=${braille} · caret/textLen=${snapshot.caret}/${snapshot.text.length} · ${diffDetail}`,
    );
  }

  private confirmationError(pending: PendingBatch, { snapshot, error }: UnconfirmedRead) {
    if (error) return error;
    if (snapshot) {
      this.recordMismatchDiagnostic(pending, snapshot);
    }
    const { batch, lowWatermark } = pending;
    const difference = snapshot && !matchWindow(snapshot, this.anchor, batch.before, this.readWindow) &&
      !matchWindow(snapshot, this.anchor, batch.after, this.readWindow, batch.before, lowWatermark)
      ? describeDifference(snapshot, this.anchor, batch.after) : undefined;
    return new TypingError(difference ?? '可读范围或正文变化暂时无法核对。', 'evidence', { accessibilityHelp: false });
  }

  private publishPause(error: TypingError) {
    const pending = this.pending;
    const last = pending !== undefined && this.confirmed + pending.batch.steps.length >= this.plan.steps.length;
    const vetoHint = pending && (pending.retryVetoed || pending.retried)
      ? '若无法自动核对，可点「停止」后点击「检查光标位置」，支持直接从断点续写。'
      : '';
    const detail = pending
      ? `${last ? '整段正文待核对。' : '上一键待核对。'}${pending.retried ? '已补发一次。' : ''}${error.message}核对通过后才会继续。${vetoHint}`
      : error.message;
    this.options.publish({
      phase: pending || error.kind === 'conversion' || error.kind === 'evidence' ? 'reconcile' : 'paused',
      message: detail,
      canResume: !this.invalid,
      accessibilityHelp: error.accessibilityHelp,
    });
  }

  private stopMessage() {
    return this.pending ? '已停止。上一键的写入状态待核对，请查看文档正文。' : '已停止。已确认的输入保留在文档中。';
  }

  private async end(phase: 'complete' | 'stopped' | 'blocked', message: string, accessibilityHelp = false) {
    this.active = true;
    this.host.closeGuard();
    const released = await this.reader.detach().then(() => true, () => false);
    this.record(released ? '调试连接已释放' : 'Chrome 未确认调试连接已释放');
    this.active = false;
    this.options.finished();
    const stoppedDuringCleanup = this.stopRequested && phase !== 'stopped';
    this.options.publish({ phase: stoppedDuringCleanup ? 'stopped' : phase,
      message: (stoppedDuringCleanup ? this.stopMessage() : message) + (released ? '' : ' Chrome 未确认调试连接已释放。'),
      canResume: false, checkedTabId: null, checkedRevision: null, accessibilityHelp });
  }
}

export async function moveBack(record: WindowReturn): Promise<boolean> {
  const original = await chrome.windows.get(record.originalWindowId).catch(() => null);
  const tab = await chrome.tabs.get(record.tabId).catch(() => null);
  if (!tab || !original) return false;
  if (tab.windowId === record.originalWindowId) return true;
  if (tab.windowId !== record.windowId) return false;
  await chrome.tabs.move(record.tabId, { windowId: record.originalWindowId, index: record.index });
  if (tab.pinned !== record.pinned) await chrome.tabs.update(record.tabId, { pinned: record.pinned }).catch(() => undefined);
  if (record.groupId >= 0) {
    await chrome.tabs.group({ tabIds: record.tabId, groupId: record.groupId }).catch(() => undefined);
  }
  await chrome.tabs.move(record.tabId, { index: record.index }).catch(() => undefined);
  return true;
}

