import assert from 'node:assert/strict';
import test from 'node:test';
import { FixedRhythmProvider } from '../src/rhythm.ts';
import { TypingRun } from '../src/runner.ts';
import { anchorAt, compilePlan, compileText } from '../src/trajectory.ts';

function createFakeEnvironment(initialText = 'Before ', initialCaret = 7, options = {}) {
  let text = initialText;
  let caret = initialCaret;
  let attached = false;
  let guarded = false;
  let focused = true;
  let onGuardFault;
  let droppedOnce = false;
  let focusWindowCalls = 0;
  let resyncCalls = 0;
  let failReadUntilResync = false;
  let transientUnreadableReads = options.transientUnreadableReads ?? 0;
  let readDriftPx = 0;
  const detachListeners = new Set();
  const keyEvents = [];

  const binding = {
    tabId: 101,
    windowId: 1,
    fileId: 'doc-file-1',
    documentTab: 't.0',
    documentId: 'doc-id-1',
    page: {
      instance: 'page-instance-1',
      url: 'https://docs.google.com/document/d/doc-file-1/edit?tab=t.0',
      documentTabMarker: 't.0',
      ambiguousTab: false,
      visible: true,
      guarded: false,
    },
  };

  let currentBinding = { ...binding, page: { ...binding.page } };

  function currentReadValue() {
    const braille = options.braille === true;
    const cropStart = options.cropStart && text.length >= (options.cropWhenLengthAtLeast ?? 0)
      ? Math.min(options.cropStart, caret)
      : 0;
    const visibleText = text.slice(cropStart);
    const visibleCaret = caret - cropStart;
    const pageNum = cropStart > 0 ? 1 : 0;
    const xDrift = options.getReadDriftPx ? options.getReadDriftPx() : readDriftPx;
    const canvasPosition = braille ? `${pageNum}:${24 + visibleCaret * 7 + xDrift}:24` : undefined;
    return {
      text: visibleText,
      caret: visibleCaret,
      canvasPosition,
      terminalFiller: false,
      ...(braille ? { paragraphAXText: visibleText } : {}),
    };
  }

  const client = {
    async attach() {
      attached = true;
    },
    async detach() {
      attached = false;
    },
    async sendCommand(method, params = {}) {
      if (!attached) throw new Error('detached');
      switch (method) {
        case 'Emulation.setFocusEmulationEnabled':
        case 'Accessibility.enable':
        case 'Runtime.releaseObjectGroup':
          return {};
        case 'Accessibility.disable':
          resyncCalls++;
          failReadUntilResync = false;
          return {};
        case 'Page.getFrameTree':
          return { frameTree: { frame: { id: 'frame-1' } } };
        case 'Page.createIsolatedWorld':
          return { executionContextId: 11 };
        case 'Runtime.evaluate':
          if (typeof params.expression === 'string' && params.expression.includes('refocusDocsEditorIfIdle')) {
            return { result: { value: true } };
          }
          if (failReadUntilResync) {
            return { result: {} };
          }
          return { result: { objectId: 'editor-1' } };
        case 'Runtime.callFunctionOn':
          if (transientUnreadableReads > 0) {
            transientUnreadableReads--;
            return { result: { value: { problem: 'mode' } } };
          }
          return { result: { value: currentReadValue() } };
        case 'Accessibility.getPartialAXTree': {
          const snapshot = currentReadValue();
          return {
            nodes: [
              {
                backendDOMNodeId: 55,
                ignored: false,
                role: { value: 'textbox' },
                value: { value: snapshot.text },
                properties: [
                  { name: 'focused', value: { value: true } },
                  { name: 'editable', value: { value: options.braille ? 'richtext' : 'plaintext' } },
                  ...(options.braille ? [{ name: 'multiline', value: { value: true } }] : []),
                  { name: 'readonly', value: { value: false } },
                  { name: 'disabled', value: { value: false } },
                ],
              },
            ],
          };
        }
        case 'Input.dispatchKeyEvent': {
          if (options.beforeKeyDispatch) {
            options.beforeKeyDispatch(params, keyEvents);
            if (!attached) throw new Error('Target is not attached');
          }
          const entry = {
            type: params.type,
            key: params.key,
            code: params.code,
            modifiers: params.modifiers ?? 0,
            time: performance.now(),
          };
          keyEvents.push(entry);
          if (params.type === 'keyDown' && typeof params.text === 'string') {
            if ((options.dropOnce && !droppedOnce && params.text === options.dropOnce) ||
                options.dropPredicate?.(params)) {
              droppedOnce = true;
            } else {
              const ch = params.text === '\r' ? '\n' : params.text;
              text = text.slice(0, caret) + ch + text.slice(caret);
              caret += ch.length;
              options.onKeyDown?.(ch);
            }
          } else if (params.type === 'rawKeyDown' && params.key === 'Backspace' && caret > 0) {
            text = text.slice(0, caret - 1) + text.slice(caret);
            caret -= 1;
            options.onKeyDown?.('Backspace');
          }
          options.onKeyEvent?.(entry, keyEvents);
          return {};
        }
        default:
          throw new Error(`Unexpected command ${method}`);
      }
    },
    onDetach(listener) {
      detachListeners.add(listener);
      return () => detachListeners.delete(listener);
    },
    emitDetach(reason = 'target_closed') {
      attached = false;
      for (const listener of [...detachListeners]) listener(reason);
    },
  };

  const host = {
    get guarded() {
      return guarded;
    },
    createCdpClient() {
      return client;
    },
    async readTarget() {
      return {
        binding: { ...currentBinding, page: { ...currentBinding.page, guarded } },
        focused,
      };
    },
    async focusWindow() {
      focusWindowCalls++;
      focused = true;
    },
    async armGuard(_binding, onFault) {
      guarded = true;
      onGuardFault = onFault;
    },
    closeGuard() {
      guarded = false;
      onGuardFault = undefined;
    },
    async moveToWindow({ binding: b, setMoving }) {
      setMoving(true);
      const movedBinding = { ...b, windowId: 2, page: { ...b.page } };
      currentBinding = movedBinding;
      return {
        binding: movedBinding,
        moveRecord: { tabId: b.tabId, windowId: 2, originalWindowId: 1, index: 0, pinned: false, groupId: -1 },
        originalWindowOpen: true,
      };
    },
    async moveBack() {
      return true;
    },
  };

  const anchor = anchorAt({
    text: initialText,
    caret: initialCaret,
    editorNode: 55,
    ...(options.braille ? { canvasPosition: `0:${24 + initialCaret * 7}:24`, brailleParagraphs: true } : {}),
  });
  return {
    binding: currentBinding,
    anchor,
    host,
    client,
    keyEvents,
    get text() { return text; },
    get guarded() { return guarded; },
    get attached() { return attached; },
    get focusWindowCalls() { return focusWindowCalls; },
    get resyncCalls() { return resyncCalls; },
    setFocused(value) { focused = value; },
    setFailReadUntilResync(value) { failReadUntilResync = value; },
    setReadDriftPx(value) { readDriftPx = value; },
    triggerGuardFault(err) { onGuardFault?.(err); },
  };
}

function runTyping(env, plan, rhythm = new FixedRhythmProvider(5, 5), extraOptions = {}) {
  const states = [];
  let finishedResolve;
  const done = new Promise((resolve) => { finishedResolve = resolve; });
  let latestState = { phase: 'idle', sent: 0, confirmed: 0, retries: 0, diagnostics: [] };

  const runner = new TypingRun({
    checked: { binding: env.binding, anchor: env.anchor, plan },
    pauseOnBlur: () => Boolean(extraOptions.pauseOnBlur),
    navigationPending: () => false,
    publish(change) {
      latestState = { ...latestState, ...change };
      states.push(latestState);
    },
    rememberWindow() {},
    onProgress: extraOptions.onProgress,
    finished() {
      finishedResolve();
    },
    host: env.host,
    rhythm,
  });

  return {
    runner,
    states,
    done,
    latest: () => latestState,
  };
}

async function waitFor(predicate, timeoutMs = 6000) {
  const deadline = performance.now() + timeoutMs;
  while (performance.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  throw new Error('Timed out waiting for condition');
}

test('TypingRun completes a full run via injected RunnerHost and CdpClient with zero chrome globals', async () => {
  const env = createFakeEnvironment('Before | after', 8);
  const steps = compilePlan([
    { kind: 'character', character: 'H', ikiMs: 5, dwellMs: 5 },
    { kind: 'character', character: 'i', ikiMs: 5, dwellMs: 5 },
    { kind: 'enter', ikiMs: 5, dwellMs: 5 },
    { kind: 'character', character: '!', ikiMs: 5, dwellMs: 5 },
  ], 'Hi\n!');
  const plan = { text: 'Hi\n!', fixture: false, steps };

  const handle = runTyping(env, plan);
  handle.runner.start();
  await handle.done;

  assert.equal(handle.latest().phase, 'complete');
  assert.equal(handle.latest().sent, 4);
  assert.equal(handle.latest().confirmed, 4);
  assert.equal(env.text, 'Before |Hi\n! after');
  assert.equal(env.guarded, false);
});

test('TypingRun supports pause/resume across batches and handles external debugger detach through RunnerHost', async () => {
  const typed = [];
  let env;
  let handleRef;
  let pausedOnce = false;
  let detachedOnce = false;
  env = createFakeEnvironment('', 0, {
    beforeKeyDispatch(params) {
      if (!detachedOnce && params.type === 'keyDown' && params.key === 'D') {
        detachedOnce = true;
        env.client.emitDetach('target_closed');
      }
    },
    onKeyDown(ch) {
      typed.push(ch);
    },
  });
  const plan = compileText('AB CD', { linear: true });

  handleRef = runTyping(env, plan, new FixedRhythmProvider(30, 10), {
    onProgress(progress) {
      if (!pausedOnce && progress.confirmed === 3) {
        pausedOnce = true;
        handleRef.runner.pause();
      }
    },
  });
  handleRef.runner.start();
  await waitFor(() => handleRef.latest().phase === 'paused');
  assert.equal(env.text, 'AB ');

  handleRef.runner.resume();
  await waitFor(() => handleRef.latest().phase === 'paused' || handleRef.latest().phase === 'reconcile');
  assert.match(handleRef.latest().message, /调试器已断开/);
  assert.equal(env.guarded, false);

  handleRef.runner.resume();
  await handleRef.done;
  assert.equal(handleRef.latest().phase, 'complete');
  assert.equal(env.text, 'AB CD');
  assert.deepEqual(typed, ['A', 'B', ' ', 'C', 'D']);
});

test('TypingRun stalls in reconcile if a positional edit leaves canvasPosition stale', async () => {
  let text = '';
  let caret = 0;
  let attached = false;
  let guarded = false;
  const binding = {
    tabId: 202,
    windowId: 1,
    fileId: 'doc-stale',
    documentTab: 't.0',
    documentId: 'doc-id-stale',
    page: {
      instance: 'inst-stale',
      url: 'https://docs.google.com/document/d/doc-stale/edit?tab=t.0',
      documentTabMarker: 't.0',
      ambiguousTab: false,
      visible: true,
      guarded: false,
    },
  };
  const client = {
    async attach() { attached = true; },
    async detach() { attached = false; },
    async sendCommand(method, params = {}) {
      if (!attached) throw new Error('detached');
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'f1' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 1 };
      if (method === 'Runtime.evaluate') return { result: { objectId: 'ed1' } };
      if (method === 'Runtime.callFunctionOn') {
        return { result: { value: { text, caret, canvasPosition: '0:24:24', terminalFiller: false } } };
      }
      if (method === 'Accessibility.getPartialAXTree') {
        return {
          nodes: [{
            backendDOMNodeId: 88,
            ignored: false,
            role: { value: 'textbox' },
            value: { value: text },
            properties: [
              { name: 'focused', value: { value: true } },
              { name: 'editable', value: { value: 'richtext' } },
              { name: 'multiline', value: { value: true } },
            ],
          }],
        };
      }
      if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown' && typeof params.text === 'string') {
        text += params.text;
        caret += params.text.length;
      }
      return {};
    },
    onDetach() { return () => {}; },
  };
  const host = {
    get guarded() { return guarded; },
    createCdpClient() { return client; },
    async readTarget() { return { binding: { ...binding, page: { ...binding.page, guarded } }, focused: true }; },
    async armGuard() { guarded = true; },
    closeGuard() { guarded = false; },
    async moveToWindow() { return null; },
    async moveBack() { return true; },
  };
  const anchor = anchorAt({ text: '', caret: 0, editorNode: 88, canvasPosition: '0:24:24' });
  const plan = { text: 'T', fixture: false, steps: compilePlan([{ kind: 'character', character: 'T', ikiMs: 5, dwellMs: 5 }], 'T') };
  const handle = runTyping({ binding, anchor, host }, plan);
  handle.runner.start();
  await waitFor(() => handle.latest().phase === 'reconcile');
  assert.equal(handle.latest().confirmed, 0);
  assert.equal(handle.latest().retries, 0);
  handle.runner.stop();
  await handle.done;
});

test('TypingRun self-heals a mid-batch dropped key with reaction pause, backspace, and retype', async () => {
  const env = createFakeEnvironment('', 0, { dropOnce: 'b' });
  const plan = compileText('abc', { linear: true });

  const handle = runTyping(env, plan, new FixedRhythmProvider(10, 5));
  handle.runner.start();
  await handle.done;

  const final = handle.latest();
  assert.equal(final.phase, 'complete');
  assert.equal(final.sent, 3);
  assert.equal(final.confirmed, 3);
  assert.equal(final.retries, 1);
  assert.equal(env.text, 'abc');

  const keyDowns = env.keyEvents.filter((e) => e.type === 'keyDown' || e.type === 'rawKeyDown');
  assert.deepEqual(
    keyDowns.map((e) => e.key),
    ['a', 'b', 'c', 'Backspace', 'b', 'c'],
  );
  // Reaction pause before self-healing Backspace must be >= 250ms (280ms configured)
  const bsTime = keyDowns[3].time;
  const lastInitialTime = keyDowns[2].time;
  assert(bsTime - lastInitialTime >= 250, `Expected >=250ms before healing backspace, got ${bsTime - lastInitialTime}`);
});

test('TypingRun self-heals inside a cropped Braille readback window when overlap is unique', async () => {
  const prefix = 'Alpha bravo charlie delta echo '; // 31 chars
  const env = createFakeEnvironment(prefix, prefix.length, {
    braille: true,
    cropStart: 10,
    cropWhenLengthAtLeast: prefix.length + 1,
    dropOnce: 'o',
  });
  const plan = compileText('world', { linear: true });

  const handle = runTyping(env, plan, new FixedRhythmProvider(10, 5));
  handle.runner.start();
  await handle.done;

  const final = handle.latest();
  assert.equal(final.phase, 'complete');
  assert.equal(final.retries, 1);
  assert.equal(final.confirmed, 5);
  assert.equal(env.text, prefix + 'world');
  assert(final.diagnostics.some((d) => d.event === '读回裁剪，重叠唯一'));
  assert.deepEqual(
    env.keyEvents.filter((e) => e.type === 'keyDown' || e.type === 'rawKeyDown').map((e) => e.key),
    ['w', 'o', 'r', 'l', 'd', 'Backspace', 'Backspace', 'Backspace', 'o', 'r', 'l', 'd'],
  );
});

test('TypingRun executes rollover key order on same-modifier pairs and prevents Shift crosstalk across case changes', async () => {
  const rolloverRhythm = {
    name: 'rollover-test',
    async predictTimings(steps) {
      return steps.map(() => ({ ikiMs: 45, dwellMs: 95 }));
    },
  };

  // Case 1: 'Th' (Shift 8 -> 0) MUST release T before pressing h
  const envShift = createFakeEnvironment('', 0);
  const handleShift = runTyping(envShift, compileText('Th', { linear: true }), rolloverRhythm);
  handleShift.runner.start();
  await handleShift.done;
  assert.deepEqual(
    envShift.keyEvents.map((e) => `${e.type}:${e.code}`),
    ['keyDown:KeyT', 'keyUp:KeyT', 'keyDown:KeyH', 'keyUp:KeyH'],
  );

  // Case 2: 'th' (Shift 0 -> 0) overlaps cleanly (down t -> down h -> up t -> up h)
  const envLower = createFakeEnvironment('', 0);
  const handleLower = runTyping(envLower, compileText('th', { linear: true }), rolloverRhythm);
  handleLower.runner.start();
  await handleLower.done;
  assert.deepEqual(
    envLower.keyEvents.map((e) => `${e.type}:${e.code}`),
    ['keyDown:KeyT', 'keyDown:KeyH', 'keyUp:KeyT', 'keyUp:KeyH'],
  );
});

test('TypingRun releases held keys immediately on mid-batch pause and cleanly resumes to completion', async () => {
  let handleRef;
  let paused = false;
  const env = createFakeEnvironment('', 0, {
    onKeyEvent(entry) {
      if (!paused && entry.type === 'keyDown' && entry.code === 'KeyB') {
        paused = true;
        handleRef.runner.pause();
      }
    },
  });
  const slowRollover = {
    name: 'slow-rollover',
    async predictTimings(steps) {
      return steps.map(() => ({ ikiMs: 50, dwellMs: 140 }));
    },
  };
  const plan = compileText('abcdef', { linear: true });
  handleRef = runTyping(env, plan, slowRollover);
  handleRef.runner.start();

  await waitFor(() => handleRef.latest().phase === 'paused' || handleRef.latest().phase === 'reconcile');
  // Every dispatched keyDown before pause must have a matching keyUp (zero stuck keys)
  const downs = env.keyEvents.filter((e) => e.type === 'keyDown').map((e) => e.code);
  const ups = env.keyEvents.filter((e) => e.type === 'keyUp').map((e) => e.code);
  assert.equal(downs.length, ups.length, `Stuck keys detected: downs=${downs}, ups=${ups}`);
  assert.deepEqual(downs.slice().sort(), ups.slice().sort());

  handleRef.runner.resume();
  await handleRef.done;
  assert.equal(handleRef.latest().phase, 'complete');
  assert.equal(env.text, 'abcdef');
});

test('TypingRun recovers from mid-batch debugger detach dropping an in-flight key and resumes cleanly', async () => {
  // Case 1: detach occurs before key 'd' ack (truncates cleanly to acknowledged prefix 'abc')
  let detachedOnce = false;
  let envRef;
  const env = createFakeEnvironment('', 0, {
    beforeKeyDispatch(params) {
      if (!detachedOnce && params.type === 'keyDown' && params.key === 'd') {
        detachedOnce = true;
        envRef.client.emitDetach('canceled_by_user');
      }
    },
  });
  envRef = env;

  const plan = compileText('abcdef', { linear: true });
  const handle = runTyping(env, plan, new FixedRhythmProvider(40, 20));
  handle.runner.start();

  await waitFor(() => handle.latest().phase === 'paused' || handle.latest().phase === 'reconcile');
  assert.match(handle.latest().message, /调试器已断开/);
  assert.equal(env.text, 'abc');

  handle.runner.resume();
  await handle.done;

  let final = handle.latest();
  assert.equal(final.phase, 'complete');
  assert.equal(final.confirmed, 6);
  assert.equal(final.sent, 6);
  assert.equal(env.text, 'abcdef');

  // Case 2: key 'd' was acked before detach yet dropped by editor -> tryReconcilePartialPrefix aligns prefix 'abc'
  let droppedAndDetached = false;
  let env2Ref;
  const env2 = createFakeEnvironment('', 0, {
    dropPredicate(params) {
      return !droppedAndDetached && params.type === 'keyDown' && params.key === 'd';
    },
    onKeyEvent(entry) {
      if (!droppedAndDetached && entry.type === 'keyDown' && entry.key === 'd') {
        droppedAndDetached = true;
        env2Ref.client.emitDetach('canceled_by_user');
      }
    },
  });
  env2Ref = env2;

  const handle2 = runTyping(env2, plan, new FixedRhythmProvider(40, 20));
  handle2.runner.start();

  await waitFor(() => handle2.latest().phase === 'paused' || handle2.latest().phase === 'reconcile');
  assert.match(handle2.latest().message, /调试器已断开/);
  assert.equal(env2.text, 'abc');

  handle2.runner.resume();
  await handle2.done;

  final = handle2.latest();
  assert.equal(final.phase, 'complete');
  assert.equal(final.confirmed, 6);
  assert.equal(final.sent, 6);
  assert.equal(env2.text, 'abcdef');
  assert(final.diagnostics.some((d) => d.event === '部分派发已对齐'));
});

test('TypingRun detaches debugger on pause, calls host.focusWindow on resume, and emits progress checkpoints', async () => {
  const progressEvents = [];
  const env = createFakeEnvironment('', 0);
  const plan = compileText('AB CD', { linear: true });
  let handle;
  let pausedOnce = false;

  handle = runTyping(env, plan, new FixedRhythmProvider(30, 10), {
    pauseOnBlur: true,
    onProgress(progress) {
      progressEvents.push(progress);
      if (!pausedOnce && progress.confirmed === 3) {
        pausedOnce = true;
        env.setFocused(false);
        handle.runner.pause();
      }
    },
  });
  handle.runner.start();
  await waitFor(() => handle.latest().phase === 'paused');
  assert.equal(env.attached, false, 'Pause must detach debugger session cleanly');

  const focusBeforeResume = env.focusWindowCalls;
  handle.runner.resume();
  await handle.done;

  assert.equal(handle.latest().phase, 'complete');
  assert.equal(env.focusWindowCalls, focusBeforeResume + 1);
  assert.equal(env.text, 'AB CD');
  assert.equal(progressEvents[0]?.confirmedText, 'AB ');
  assert.equal(progressEvents.at(-1)?.done, true);
  assert.equal(progressEvents.at(-1)?.confirmedText, 'AB CD');
});

test('TypingRun reconciles tail drop and self-heals mid-batch drop after transient blur interrupt without losing mayRetry', async () => {
  const { TypingError } = await import('../src/shared.ts');

  // Case 1: blur interrupts mid-batch while trailing key 'c' was dropped -> aligns 'ab' with 0 retries
  let env1;
  let blurFired1 = false;
  env1 = createFakeEnvironment('', 0, {
    dropPredicate(params) {
      return !blurFired1 && params.type === 'keyDown' && params.key === 'c';
    },
    onKeyEvent(entry) {
      if (!blurFired1 && entry.type === 'keyDown' && entry.key === 'c') {
        blurFired1 = true;
        env1.triggerGuardFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
      }
    },
  });
  const handle1 = runTyping(env1, compileText('abcd', { linear: true }), new FixedRhythmProvider(25, 10));
  handle1.runner.start();
  await waitFor(() => handle1.latest().phase === 'paused' || handle1.latest().phase === 'reconcile');
  assert.equal(env1.text, 'ab');

  handle1.runner.resume();
  await handle1.done;
  assert.equal(handle1.latest().phase, 'complete');
  assert.equal(handle1.latest().retries, 0);
  assert.equal(env1.text, 'abcd');

  // Case 2: blur interrupts right after batch dispatch where mid-batch key 'b' dropped (actual='acd') -> self-heals once
  let env2;
  let blurFired2 = false;
  env2 = createFakeEnvironment('', 0, {
    dropOnce: 'b',
    onKeyEvent(entry) {
      if (!blurFired2 && entry.type === 'keyUp' && entry.key === 'd') {
        blurFired2 = true;
        env2.triggerGuardFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
      }
    },
  });
  const handle2 = runTyping(env2, compileText('abcd', { linear: true }), new FixedRhythmProvider(20, 10));
  handle2.runner.start();
  await waitFor(() => handle2.latest().phase === 'paused' || handle2.latest().phase === 'reconcile');
  assert.equal(env2.text, 'acd');

  handle2.runner.resume();
  await handle2.done;
  assert.equal(handle2.latest().phase, 'complete');
  assert.equal(handle2.latest().retries, 1);
  assert.equal(env2.text, 'abcd');
});

test('TypingRun resyncs focus/AX once on resume when editor focus temporarily drops without discarding pending retry', async () => {
  const { TypingError } = await import('../src/shared.ts');
  let env;
  let blurFired = false;
  env = createFakeEnvironment('', 0, {
    dropPredicate(params) {
      return !blurFired && params.type === 'keyDown' && params.key === 'c';
    },
    onKeyEvent(entry) {
      if (!blurFired && entry.type === 'keyDown' && entry.key === 'c') {
        blurFired = true;
        env.triggerGuardFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
      }
    },
  });

  const handle = runTyping(env, compileText('abcd', { linear: true }), new FixedRhythmProvider(25, 10));
  handle.runner.start();
  await waitFor(() => handle.latest().phase === 'paused' || handle.latest().phase === 'reconcile');

  // Simulate stale focus/AX state right when resume starts until resyncFocus() runs
  env.setFailReadUntilResync(true);
  handle.runner.resume();
  await handle.done;

  const final = handle.latest();
  assert.equal(final.phase, 'complete');
  assert.equal(env.resyncCalls, 1);
  assert(final.diagnostics.some((d) => d.event === '重新同步编辑器焦点与无障碍树'));
  assert.equal(env.text, 'abcd');
});

test('TypingRun tolerates <= 2px canvasPosition drift between batches while rejecting > 2px drift', async () => {
  const envOk = createFakeEnvironment('Hi', 2, { braille: true });
  const handleOk = runTyping(envOk, compileText(' AB', { linear: true }), new FixedRhythmProvider(20, 5), {
    onProgress(progress) {
      if (progress.confirmed === 1) envOk.setReadDriftPx(2); // Simulate +2px render jitter before batch 2
    },
  });
  handleOk.runner.start();
  await handleOk.done;
  assert.equal(handleOk.latest().phase, 'complete');
  assert.equal(envOk.text, 'Hi AB');

  let drift = 0;
  const envBad = createFakeEnvironment('Hi', 2, {
    braille: true,
    getReadDriftPx: () => drift,
  });
  const handleBad = runTyping(envBad, compileText(' AB', { linear: true }), new FixedRhythmProvider(20, 5), {
    onProgress(progress) {
      if (progress.confirmed === 1) drift = 4; // >2px shift without typing must fail verification
    },
  });
  handleBad.runner.start();
  await waitFor(() => handleBad.latest().phase === 'reconcile');
  assert.match(handleBad.latest().message, /光标的页面位置/);
  handleBad.runner.stop();
  await handleBad.done;
});

test('TypingRun enforces single retry budget across suppressed-key pause/resume, 90px caret shift, and unreadable ordinary reads', async () => {
  const { TypingError } = await import('../src/shared.ts');

  // 1. Suppressed single key paused mid-confirmation gets at most 1 retry (2 keydowns total, not 3)
  let suppressedEnv;
  let pausedOnce = false;
  suppressedEnv = createFakeEnvironment('', 0, {
    dropPredicate: () => true,
    onKeyEvent(entry) {
      if (!pausedOnce && entry.type === 'keyUp' && entry.key === 'x') {
        pausedOnce = true;
        suppressedEnv.triggerGuardFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
      }
    },
  });
  const suppressedHandle = runTyping(suppressedEnv, compileText('x', { linear: true }), new FixedRhythmProvider(10, 5));
  suppressedHandle.runner.start();
  await waitFor(() => suppressedHandle.latest().phase === 'paused' || suppressedHandle.latest().phase === 'reconcile');
  suppressedHandle.runner.resume();
  await waitFor(() => suppressedHandle.latest().phase === 'reconcile');
  assert.equal(suppressedHandle.latest().retries, 1);
  assert.equal(suppressedEnv.keyEvents.filter((e) => e.type === 'keyDown' && e.key === 'x').length, 2);
  suppressedHandle.runner.stop();
  await suppressedHandle.done;

  // 2. Dropped key with 90px caret shift blocks recovery before dispatching any retry
  let shiftEnv;
  let shiftTriggered = false;
  shiftEnv = createFakeEnvironment('Hi', 2, {
    braille: true,
    dropPredicate: () => true,
    onKeyEvent(entry) {
      if (!shiftTriggered && entry.type === 'keyUp' && entry.key === 'x') {
        shiftTriggered = true;
        shiftEnv.setReadDriftPx(90);
        shiftEnv.triggerGuardFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
      }
    },
  });
  const shiftHandle = runTyping(shiftEnv, compileText('x', { linear: true }), new FixedRhythmProvider(10, 5));
  shiftHandle.runner.start();
  await waitFor(() => shiftHandle.latest().phase === 'paused' || shiftHandle.latest().phase === 'reconcile');
  shiftHandle.runner.resume();
  await waitFor(() => shiftHandle.latest().phase === 'reconcile');
  assert.equal(shiftHandle.latest().retries, 0);
  assert.equal(shiftEnv.keyEvents.filter((e) => e.type === 'keyDown').length, 1);
  shiftHandle.runner.stop();
  await shiftHandle.done;

  // 3. Ordinary confirmation with initial unreadable 'mode' observations vetoes retry even if text becomes readable
  let unreadableBeforeConfirm = 0;
  const ordinaryEnv = createFakeEnvironment('', 0, {
    dropOnce: 'x',
    beforeKeyDispatch() {
      unreadableBeforeConfirm++;
    },
    transientUnreadableReads: 0,
  });
  // Inject transient mode failure right after key 'x' dispatches on first confirm
  const origSend = ordinaryEnv.host.createCdpClient().sendCommand;
  let dispatchedX = false;
  let modeReads = 2;
  const wrappedClient = {
    ...ordinaryEnv.host.createCdpClient(),
    async sendCommand(method, params) {
      if (method === 'Input.dispatchKeyEvent' && params?.key === 'x') dispatchedX = true;
      if (dispatchedX && method === 'Runtime.callFunctionOn' && modeReads > 0) {
        modeReads--;
        return { result: { value: { problem: 'mode' } } };
      }
      return origSend(method, params);
    },
  };
  ordinaryEnv.host.createCdpClient = () => wrappedClient;
  const ordinaryHandle = runTyping(ordinaryEnv, compileText('x', { linear: true }), new FixedRhythmProvider(10, 5));
  ordinaryHandle.runner.start();
  await waitFor(() => ordinaryHandle.latest().phase === 'reconcile');
  assert.equal(ordinaryHandle.latest().retries, 0);
  assert.equal(ordinaryEnv.keyEvents.filter((e) => e.type === 'keyDown').length, 1);
  ordinaryHandle.runner.stop();
  await ordinaryHandle.done;
  assert(unreadableBeforeConfirm >= 1);
});
