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
  let onGuardFault;
  let droppedOnce = false;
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
    const canvasPosition = braille ? `${pageNum}:${24 + visibleCaret * 7}:24` : undefined;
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
        case 'Page.getFrameTree':
          return { frameTree: { frame: { id: 'frame-1' } } };
        case 'Page.createIsolatedWorld':
          return { executionContextId: 11 };
        case 'Runtime.evaluate':
          return { result: { objectId: 'editor-1' } };
        case 'Runtime.callFunctionOn':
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
        focused: true,
      };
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
    triggerGuardFault(err) { onGuardFault?.(err); },
  };
}

function runTyping(env, plan, rhythm = new FixedRhythmProvider(5, 5)) {
  const states = [];
  let finishedResolve;
  const done = new Promise((resolve) => { finishedResolve = resolve; });
  let latestState = { phase: 'idle', sent: 0, confirmed: 0, retries: 0, diagnostics: [] };

  const runner = new TypingRun({
    checked: { binding: env.binding, anchor: env.anchor, plan },
    pauseOnBlur: () => false,
    navigationPending: () => false,
    publish(change) {
      latestState = { ...latestState, ...change };
      states.push(latestState);
    },
    rememberWindow() {},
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
  const env = createFakeEnvironment('', 0, {
    onKeyDown(ch) {
      typed.push(ch);
    },
  });
  const plan = compileText('AB CD', { linear: true });

  const handle = runTyping(env, plan, new FixedRhythmProvider(15, 5));
  handle.runner.start();
  await waitFor(() => handle.latest().confirmed === 3); // Batch 1: 'AB '
  handle.runner.pause();
  await waitFor(() => handle.latest().phase === 'paused');
  assert.equal(env.text, 'AB ');

  handle.runner.resume();
  await waitFor(() => handle.latest().sent >= 4);
  env.client.emitDetach('target_closed');
  await waitFor(() => handle.latest().phase === 'paused' || handle.latest().phase === 'reconcile');
  assert.match(handle.latest().message, /调试器已断开/);
  assert.equal(env.guarded, false);

  handle.runner.resume();
  await handle.done;
  assert.equal(handle.latest().phase, 'complete');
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
