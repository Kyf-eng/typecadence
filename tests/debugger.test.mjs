import assert from 'node:assert/strict';
import test from 'node:test';
import { CANVAS_CARET_ERROR_MESSAGE, DebuggerSession, parseRead, readLiveEditor, verifyAX } from '../src/debugger.ts';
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

test('DebuggerSession marks frame-level read races transient while keeping mode/structure non-transient', async () => {
  let flip = false;
  const raceClient = createMockCdpClient('Hello', 5, {
    nextReadValue() {
      flip = !flip;
      return { text: flip ? 'Hello' : 'Hell', caret: flip ? 5 : 4, terminalFiller: false };
    },
  });
  const raceSession = new DebuggerSession(raceClient);
  await raceSession.enable();
  await assert.rejects(
    () => raceSession.read(),
    (err) => err instanceof TypingError && err.kind === 'evidence' && err.transient === true,
  );
  await raceSession.detach();

  assert.throws(
    () => verifyAX({
      backendDOMNodeId: 10,
      ignored: false,
      role: { value: 'textbox' },
      value: { value: 'Stale' },
      properties: [
        { name: 'focused', value: { value: true } },
        { name: 'editable', value: { value: 'plaintext' } },
      ],
    }, { text: 'Fresh', caret: 5, terminalFiller: false }),
    (err) => err instanceof TypingError && err.kind === 'evidence' && err.transient === true,
  );

  assert.throws(
    () => parseRead({ result: { value: { problem: 'mode' } } }),
    (err) => err instanceof TypingError && err.kind === 'evidence' && err.transient === false,
  );
  assert.throws(
    () => parseRead({ result: { value: { problem: 'canvasCaret' } } }),
    (err) => err instanceof TypingError && err.message === CANVAS_CARET_ERROR_MESSAGE && err.transient === false,
  );
});

test('readLiveEditor maps caret at soft-wrap marker text and element boundaries without throwing structure error', () => {
  const originalNode = globalThis.Node;
  globalThis.Node = { ELEMENT_NODE: 1, TEXT_NODE: 3 };
  try {
    function makeEl(tag, attrs = {}, style = {}) {
      const children = [];
      const el = {
        nodeType: 1,
        tagName: tag.toUpperCase(),
        parentNode: null,
        parentElement: null,
        ownerDocument: null,
        isConnected: true,
        style,
        attributes: attrs,
        childNodes: children,
        get children() {
          return children.filter((n) => n.nodeType === 1);
        },
        get firstChild() { return children[0] ?? null; },
        get lastChild() { return children[children.length - 1] ?? null; },
        get firstElementChild() { return this.children[0] ?? null; },
        get lastElementChild() { return this.children[this.children.length - 1] ?? null; },
        get textContent() {
          return children.map((c) => (c.nodeType === 3 ? c.nodeValue : c.textContent)).join('');
        },
        matches(sel) {
          if (sel === 'span[contenteditable="false"]:not([aria-hidden="true"],[hidden])') {
            return el.tagName === 'SPAN' && attrs.contenteditable === 'false' && !('aria-hidden' in attrs) && !('hidden' in attrs);
          }
          if (sel === '[contenteditable="false"],[aria-hidden="true"],[hidden]') {
            return attrs.contenteditable === 'false' || attrs['aria-hidden'] === 'true' || 'hidden' in attrs;
          }
          return sel.split(',').some((part) => {
            const s = part.trim();
            if (s === 'iframe.docs-texteventtarget-iframe') return el.tagName === 'IFRAME';
            if (s === '.kix-page, .kix-page-paginated' || s === '.kix-page-paginated') return attrs.class === 'kix-page-paginated';
            if (s === '.kix-cursor') return attrs.class === 'kix-cursor';
            if (s === '.kix-appview-clipped-ui-elements-container') return attrs.class === 'kix-appview-clipped-ui-elements-container';
            if (s === 'p > span[data-ri]') return el.tagName === 'SPAN' && 'data-ri' in attrs && el.parentElement?.tagName === 'P';
            if (s === 'br[role="presentation"]') return el.tagName === 'BR' && attrs.role === 'presentation';
            return false;
          });
        },
        closest() { return null; },
        querySelector() { return null; },
        querySelectorAll(sel) {
          if (sel === '.kix-page, .kix-page-paginated') return [pageEl];
          return [];
        },
        contains(target) {
          let cur = target;
          while (cur) {
            if (cur === el) return true;
            cur = cur.parentNode;
          }
          return false;
        },
        getBoundingClientRect() {
          if (attrs.id === 'kix-current-user-cursor-caret') return { left: 40, top: 20, right: 42, bottom: 38, width: 2, height: 18 };
          if (attrs.class === 'kix-page-paginated') return { left: 0, top: 0, right: 640, bottom: 330, width: 640, height: 330 };
          return { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
        },
        append(...nodes) {
          for (const node of nodes) {
            node.parentNode = el;
            node.parentElement = el;
            children.push(node);
          }
        },
      };
      return el;
    }

    function makeText(val) {
      return { nodeType: 3, nodeValue: val, parentNode: null, parentElement: null };
    }

    const p = makeEl('p');
    const run = makeEl('span', { 'data-ri': '0' }, { whiteSpace: 'pre' });
    const marker = makeEl('span', { contenteditable: 'false' });
    const textNode = makeText(' ');
    const br = makeEl('br', { role: 'presentation' });
    marker.append(textNode, br);
    run.append(marker);
    p.append(run);

    const caretEl = makeEl('div', { id: 'kix-current-user-cursor-caret' });
    const cursorEl = makeEl('div', { class: 'kix-cursor' });
    cursorEl.append(caretEl);
    const pageEl = makeEl('div', { class: 'kix-page-paginated' });
    const editorEl = makeEl('div', { class: 'kix-appview-editor' });
    editorEl.append(pageEl, cursorEl);

    const iframeEl = makeEl('iframe');
    const srMenu = makeEl('button', { id: 'docs-screenreader-menu' });
    let currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: textNode, anchorOffset: 0 };

    const topWin = {
      innerWidth: 1000,
      innerHeight: 800,
      getComputedStyle: (el) => ({ display: 'block', visibility: 'visible', opacity: '1', ...(el === caretEl ? {} : {}) }),
    };
    const topDoc = {
      activeElement: iframeEl,
      defaultView: topWin,
      getElementById: (id) => (id === 'docs-screenreader-menu' ? srMenu : id === 'kix-current-user-cursor-caret' ? caretEl : null),
      querySelector: (sel) => (sel === '.kix-appview-editor' ? editorEl : null),
      querySelectorAll: () => [],
    };
    iframeEl.ownerDocument = topDoc;

    const childWin = {
      frameElement: iframeEl,
      innerWidth: 500,
      innerHeight: 200,
      getComputedStyle: () => ({ display: 'none', visibility: 'visible', opacity: '1' }),
    };
    const docBody = makeEl('body');
    const body = makeEl('div', { contenteditable: 'true' });
    docBody.append(body);
    const childDoc = {
      body: docBody,
      activeElement: body,
      defaultView: childWin,
      getSelection: () => currentSel,
    };
    body.ownerDocument = childDoc;
    docBody.ownerDocument = childDoc;
    body.isContentEditable = true;
    body.append(p);
    Object.defineProperty(body, 'innerText', { get: () => ' \n' });
    for (const node of [p, run, marker, textNode, br]) node.ownerDocument = childDoc;

    // 1. textNode offset 0 -> caret 0
    currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: textNode, anchorOffset: 0 };
    assert.equal(readLiveEditor.call(body).caret, 0);

    // 2. textNode offset 1 -> caret 1
    currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: textNode, anchorOffset: 1 };
    assert.equal(readLiveEditor.call(body).caret, 1);

    // 3. marker element offset 0 -> caret 0
    currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: marker, anchorOffset: 0 };
    assert.equal(readLiveEditor.call(body).caret, 0);

    // 4. marker element offset 1 -> caret 1
    currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: marker, anchorOffset: 1 };
    assert.equal(readLiveEditor.call(body).caret, 1);

    // 5. invalid offset 2 on marker -> structure problem
    currentSel = { isCollapsed: true, rangeCount: 1, anchorNode: marker, anchorOffset: 2 };
    assert.deepEqual(readLiveEditor.call(body), { problem: 'structure' });
  } finally {
    globalThis.Node = originalNode;
  }
});
