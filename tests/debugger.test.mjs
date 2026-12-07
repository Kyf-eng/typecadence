import assert from 'node:assert/strict';
import test from 'node:test';
import { DebuggerSession, parseRead, verifyAX } from '../src/debugger.ts';
import { TypingError } from '../src/shared.ts';
import { compilePlan, keyParameters } from '../src/trajectory.ts';

function createMockCdpClient(initialText = 'Hello', initialCaret = 5, options = {}) {
  let attached = false;
  let text = initialText;
  let caret = initialCaret;
  const commands = [];
  const keyEvents = [];
  const detachListeners = new Set();

  const client = {
    async attach() {
      attached = true;
    },
    async detach() {
      attached = false;
    },
    async sendCommand(method, params = {}) {
      if (!attached) throw new Error('Target is not attached');
      if (options.commandDelayMs) {
        const delay = options.commandDelayMs(method, params, commands.length);
        if (delay > 0) await new Promise((resolve) => setTimeout(resolve, delay));
      }
      commands.push({ method, params });
      switch (method) {
        case 'Emulation.setFocusEmulationEnabled':
        case 'Accessibility.enable':
        case 'Accessibility.disable':
        case 'Runtime.releaseObjectGroup':
          return {};
        case 'Page.getFrameTree':
          return { frameTree: { frame: { id: 'frame-1' } } };
        case 'Page.createIsolatedWorld':
          return { executionContextId: 42 };
        case 'Runtime.evaluate':
          return options.onEvaluate ? options.onEvaluate(params) : { result: { objectId: 'editor-obj-1' } };
        case 'Runtime.callFunctionOn': {
          const readVal = options.nextReadValue ? options.nextReadValue() : {
            text,
            caret,
            terminalFiller: false,
          };
          return { result: { value: readVal } };
        }
        case 'Accessibility.getPartialAXTree':
          return {
            nodes: [
              {
                backendDOMNodeId: 77,
                ignored: false,
                role: { value: 'textbox' },
                value: { value: text },
                properties: [
                  { name: 'focused', value: { value: true } },
                  { name: 'editable', value: { value: 'plaintext' } },
                  { name: 'readonly', value: { value: false } },
                  { name: 'disabled', value: { value: false } },
                ],
              },
            ],
          };
        case 'Input.dispatchKeyEvent': {
          keyEvents.push({ type: params.type, code: params.code, key: params.key, modifiers: params.modifiers });
          if (params.type === 'keyDown' && typeof params.text === 'string') {
            const ch = params.text === '\r' ? '\n' : params.text;
            text = text.slice(0, caret) + ch + text.slice(caret);
            caret += ch.length;
          } else if (params.type === 'rawKeyDown' && params.key === 'Backspace' && caret > 0) {
            text = text.slice(0, caret - 1) + text.slice(caret);
            caret -= 1;
          }
          return {};
        }
        default:
          throw new Error(`Unexpected CDP command: ${method}`);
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
    get commands() {
      return commands;
    },
    get keyEvents() {
      return keyEvents;
    },
    get attached() {
      return attached;
    },
    get text() {
      return text;
    },
  };

  return client;
}

test('DebuggerSession works over an injected CdpClient without chrome globals', async () => {
  const client = createMockCdpClient('Left ', 5);
  const session = new DebuggerSession(client);

  await session.enable();
  assert.equal(session.attached, true);

  const snapshot = await session.read();
  assert.deepEqual(snapshot, {
    text: 'Left ',
    caret: 5,
    editorNode: 77,
    canvasPosition: undefined,
    brailleParagraphs: false,
  });

  const [stepA, stepBs] = compilePlan([
    { kind: 'character', character: 'A', ikiMs: 10, dwellMs: 10 },
    { kind: 'backspace', ikiMs: 10, dwellMs: 10 },
  ], '');
  const events = [];
  await session.dispatch(stepA, () => events.push('ackA'), () => events.push('relA'));
  await session.dispatch(stepBs, () => events.push('ackBs'), () => events.push('relBs'));
  assert.deepEqual(events, ['ackA', 'relA', 'ackBs', 'relBs']);
  assert.equal(client.text, 'Left ');

  const keyEvents = client.commands.filter((cmd) => cmd.method === 'Input.dispatchKeyEvent').map((cmd) => cmd.params);
  assert.equal(keyEvents[0].type, 'keyDown');
  assert.equal(keyEvents[1].type, 'keyUp');
  assert.equal(keyEvents[2].type, 'rawKeyDown');
  assert.equal(keyEvents[3].type, 'keyUp');

  await session.detach();
  assert.equal(session.attached, false);
  assert.equal(client.attached, false);
  assert(client.commands.some((cmd) => cmd.method === 'Emulation.setFocusEmulationEnabled' && cmd.params.enabled === false));
});

test('DebuggerSession routes external CdpClient detach once and rejects subsequent commands', async () => {
  const client = createMockCdpClient();
  const detachReasons = [];
  const session = new DebuggerSession(client, (reason) => detachReasons.push(reason));

  await session.enable();
  client.emitDetach('canceled_by_user');
  client.emitDetach('canceled_by_user');

  assert.deepEqual(detachReasons, ['canceled_by_user']);
  assert.equal(session.attached, false);
  await assert.rejects(() => session.read(), (error) => error instanceof TypingError && error.kind === 'transport');
});

test('DebuggerSession preserves single-flight FIFO ordering, supports rollover, and auto-releases heldKeys on detach/release', async () => {
  const client = createMockCdpClient('', 0, {
    commandDelayMs: (method, params) => {
      if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown' && params.code === 'KeyT') return 25;
      if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown' && params.code === 'KeyH') return 2;
      return 0;
    },
  });
  const session = new DebuggerSession(client);
  await session.enable();

  const [stepT, stepH] = compilePlan([
    { kind: 'character', character: 't', ikiMs: 50, dwellMs: 90 },
    { kind: 'character', character: 'h', ikiMs: 40, dwellMs: 60 },
  ], 'th');
  const specT = keyParameters(stepT);
  const specH = keyParameters(stepH);

  // Fire concurrently to verify FIFO command queue + rollover heldKeys tracking
  await Promise.all([
    session.dispatchKeyDown(specT),
    session.dispatchKeyDown(specH),
  ]);
  assert.equal(session.heldKeyCount, 2);
  assert.deepEqual(
    client.keyEvents.map((e) => `${e.type}:${e.code}`),
    ['keyDown:KeyT', 'keyDown:KeyH'],
  );

  // Pressing KeyT again while held releases old KeyT before new KeyT keyDown
  await session.dispatchKeyDown(specT);
  assert.equal(session.heldKeyCount, 2);
  assert.deepEqual(
    client.keyEvents.map((e) => `${e.type}:${e.code}`),
    ['keyDown:KeyT', 'keyDown:KeyH', 'keyUp:KeyT', 'keyDown:KeyT'],
  );

  // detach() must automatically release all remaining heldKeys before detaching
  await session.detach();
  assert.equal(session.heldKeyCount, 0);
  const tailEvents = client.keyEvents.slice(-2).map((e) => `${e.type}:${e.code}`).sort();
  assert.deepEqual(tailEvents, ['keyUp:KeyH', 'keyUp:KeyT']);
});

test('DebuggerSession.read accepts structured non-active blocks via paragraphAXText without marking non-canvas Braille', async () => {
  const logicalText = 'Heading\nItem 1\nLink ref\n';
  const renderedAxText = 'Heading\nItem 1\n\nLink ref\n\n\n';
  let attached = false;
  const client = {
    async attach() { attached = true; },
    async detach() { attached = false; },
    onDetach() { return () => undefined; },
    async sendCommand(method) {
      if (!attached) throw new Error('detached');
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'f1' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'Runtime.evaluate') return { result: { objectId: 'ed-1' } };
      if (method === 'Runtime.callFunctionOn') {
        return {
          result: {
            value: {
              text: logicalText,
              caret: logicalText.length,
              terminalFiller: true,
              paragraphAXText: renderedAxText,
            },
          },
        };
      }
      if (method === 'Accessibility.getPartialAXTree') {
        return {
          nodes: [{
            backendDOMNodeId: 91,
            ignored: false,
            role: { value: 'textbox' },
            value: { value: renderedAxText },
            properties: [
              { name: 'focused', value: { value: true } },
              { name: 'editable', value: { value: 'richtext' } },
              { name: 'readonly', value: { value: false } },
              { name: 'disabled', value: { value: false } },
            ],
          }],
        };
      }
      return {};
    },
  };
  const session = new DebuggerSession(client);
  await session.enable();
  const snapshot = await session.read();
  assert.equal(snapshot.text, logicalText);
  assert.equal(snapshot.brailleParagraphs, false);
  await session.detach();

  assert.throws(() => parseRead({ result: { value: { problem: 'list' } } }), (err) => err instanceof TypingError && err.kind === 'conversion' && /列表/.test(err.message));
  assert.throws(() => parseRead({ result: { value: { problem: 'link' } } }), (err) => err instanceof TypingError && err.kind === 'conversion' && /链接属性/.test(err.message));
  assert.throws(() => parseRead({ result: { value: { problem: 'table' } } }), (err) => err instanceof TypingError && err.kind === 'evidence' && /表格/.test(err.message));
  assert.doesNotThrow(() => verifyAX({
    backendDOMNodeId: 91,
    ignored: false,
    role: { value: 'textbox' },
    value: { value: renderedAxText },
    properties: [
      { name: 'focused', value: { value: true } },
      { name: 'editable', value: { value: 'richtext' } },
    ],
  }, { text: logicalText, caret: logicalText.length, terminalFiller: true, paragraphAXText: renderedAxText }));
});

test('DebuggerSession.read tolerates <= 2px canvasPosition drift and rejects larger or cross-page shifts', async () => {
  let callCount = 0;
  let positions = ['0:100:50', '0:102:49'];
  const client = createMockCdpClient('Hello', 5, {
    nextReadValue() {
      const canvasPosition = positions[callCount % 2];
      callCount++;
      return { text: 'Hello', caret: 5, canvasPosition, terminalFiller: false, paragraphAXText: 'Hello' };
    },
  });
  // Override AX properties to satisfy canvas multiline requirement.
  const origSend = client.sendCommand.bind(client);
  client.sendCommand = async (method, params) => {
    const res = await origSend(method, params);
    if (method === 'Accessibility.getPartialAXTree') {
      res.nodes[0].properties = [
        { name: 'focused', value: { value: true } },
        { name: 'editable', value: { value: 'richtext' } },
        { name: 'multiline', value: { value: true } },
      ];
    }
    return res;
  };

  const session = new DebuggerSession(client);
  await session.enable();
  const snap = await session.read();
  assert.equal(snap.canvasPosition, '0:102:49');

  callCount = 0;
  positions = ['0:100:50', '0:104:50'];
  await assert.rejects(() => session.read(), (err) => err instanceof TypingError && err.kind === 'evidence');

  callCount = 0;
  positions = ['0:100:50', '1:100:50'];
  await assert.rejects(() => session.read(), (err) => err instanceof TypingError && err.kind === 'evidence');
  await session.detach();
});

test('DebuggerSession.resyncFocus re-enables focus emulation, evaluates refocus, and refreshes Accessibility', async () => {
  const client = createMockCdpClient('Hi', 2);
  const session = new DebuggerSession(client);
  await session.enable();
  await session.relaxFocus();

  const beforeLen = client.commands.length;
  await session.resyncFocus();
  const resyncCommands = client.commands.slice(beforeLen);
  assert(resyncCommands.some((c) => c.method === 'Emulation.setFocusEmulationEnabled' && c.params.enabled === true));
  assert(resyncCommands.some((c) => c.method === 'Runtime.evaluate'));
  assert(resyncCommands.some((c) => c.method === 'Accessibility.disable'));
  assert(resyncCommands.some((c) => c.method === 'Accessibility.enable'));
  await session.detach();
});
