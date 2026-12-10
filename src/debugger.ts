import { TypingError } from './shared.ts';
import { withDeadline } from './target.ts';
import { keyParameters, sameCanvasPosition } from './trajectory.ts';
import type { BodySnapshot, KeySpec, Step } from './trajectory.ts';

export type CdpDetachListener = (reason?: string) => void;

export interface CdpClient {
  attach(): Promise<void>;
  detach(): Promise<void>;
  sendCommand<T = unknown>(method: string, params?: object): Promise<T>;
  onDetach(listener: CdpDetachListener): () => void;
}

export class ChromeDebuggerClient implements CdpClient {
  readonly target: chrome.debugger.Debuggee;

  constructor(tabId: number) {
    this.target = { tabId };
  }

  async attach(): Promise<void> {
    try {
      await chrome.debugger.attach(this.target, '1.3');
    } catch {
      throw new TypingError('无法连接 Chrome 调试器。请关闭该标签页的开发者工具或其他调试会话。', 'transport');
    }
  }

  async detach(): Promise<void> {
    await chrome.debugger.detach(this.target);
  }

  sendCommand<T = unknown>(method: string, params?: object): Promise<T> {
    return chrome.debugger.sendCommand(this.target, method, params) as Promise<T>;
  }

  onDetach(listener: CdpDetachListener): () => void {
    const handler = (source: chrome.debugger.Debuggee, reason: string) => {
      if (source.tabId === this.target.tabId) listener(reason);
    };
    chrome.debugger.onDetach.addListener(handler);
    return () => chrome.debugger.onDetach.removeListener(handler);
  }
}

const NO_BODY = '无法从当前编辑目标读回正文和折叠光标。';
const MAX_BODY = 64_000;

type RemoteResult = { result?: { objectId?: string; value?: unknown }; exceptionDetails?: object };
type AXValue = { value?: unknown };
type AXNode = {
  backendDOMNodeId?: number;
  ignored?: boolean;
  role?: AXValue;
  value?: AXValue;
  properties?: { name: string; value: AXValue }[];
};

function keyDownPayload(keySpec: KeySpec) {
  const { text, nativeCode, unmodifiedText, ...key } = keySpec;
  return {
    ...key,
    windowsVirtualKeyCode: nativeCode,
    type: keySpec.code === 'Backspace' ? 'rawKeyDown' : 'keyDown',
    ...(text === undefined ? {} : { text, unmodifiedText }),
  };
}

function keyUpPayload(keySpec: KeySpec) {
  const { text: _text, nativeCode, unmodifiedText: _unmodified, ...key } = keySpec;
  return {
    ...key,
    windowsVirtualKeyCode: nativeCode,
    type: 'keyUp',
  };
}

export class DebuggerSession {
  readonly client: CdpClient;
  readonly tabId?: number;
  attached = false;
  private contextId?: number;
  private focusEmulation = false;
  private detachUnsubscribe?: () => void;
  private readonly onExternalDetach?: CdpDetachListener;
  private commandQueue: Promise<unknown> = Promise.resolve();
  private readonly heldKeys = new Map<string, KeySpec>();

  get heldKeyCount(): number {
    return this.heldKeys.size;
  }

  constructor(clientOrTabId: number | CdpClient, onExternalDetach?: CdpDetachListener) {
    if (typeof clientOrTabId === 'number') {
      this.client = new ChromeDebuggerClient(clientOrTabId);
      this.tabId = clientOrTabId;
    } else {
      this.client = clientOrTabId;
      if (clientOrTabId instanceof ChromeDebuggerClient) {
        this.tabId = clientOrTabId.target.tabId;
      }
    }
    this.onExternalDetach = onExternalDetach;
  }

  async enable() {
    if (!this.attached) {
      try {
        await withDeadline(this.client.attach(), 3000, 'Chrome 调试器连接超时。');
      } catch (error) {
        if (error instanceof TypingError) throw error;
        throw new TypingError('无法连接 Chrome 调试器。请关闭该标签页的开发者工具或其他调试会话。', 'transport');
      }
      this.attached = true;
      this.detachUnsubscribe = this.client.onDetach((reason) => {
        if (!this.attached) return;
        this.markDetached();
        this.onExternalDetach?.(reason);
      });
    }
    // Remember the attempted override so cleanup also handles an uncertain response.
    this.focusEmulation = true;
    await this.command('Emulation.setFocusEmulationEnabled', { enabled: true });
    if (this.contextId === undefined) {
      await this.command('Accessibility.enable');
      const { frameTree: { frame } } = await this.command<{ frameTree: { frame: { id: string } } }>('Page.getFrameTree');
      const world = await this.command<{ executionContextId: number }>('Page.createIsolatedWorld', {
        frameId: frame.id, worldName: 'Docs Typing Readback',
      });
      this.contextId = world.executionContextId;
    }
  }

  markDetached() {
    this.detachUnsubscribe?.();
    this.detachUnsubscribe = undefined;
    this.attached = false;
    this.contextId = undefined;
    this.focusEmulation = false;
    this.heldKeys.clear();
    // Reset queue so any hung pre-detach promise cannot stall a fresh reattached session.
    this.commandQueue = Promise.resolve();
  }

  async releaseHeldKeys(): Promise<void> {
    await this.enqueue(async () => {
      if (this.heldKeys.size === 0) return;
      const keys = [...this.heldKeys.values()];
      this.heldKeys.clear();
      if (!this.attached) return;
      for (const keySpec of keys) {
        if (!this.attached) break;
        await this.sendRawCommand('Input.dispatchKeyEvent', keyUpPayload(keySpec)).catch(() => undefined);
      }
    });
  }

  async relaxFocus() {
    await this.releaseHeldKeys().catch(() => undefined);
    if (this.attached && this.focusEmulation) {
      await this.command('Emulation.setFocusEmulationEnabled', { enabled: false });
      this.focusEmulation = false;
    }
  }

  async resyncFocus(): Promise<void> {
    if (!this.attached) return;
    this.focusEmulation = true;
    await this.command('Emulation.setFocusEmulationEnabled', { enabled: true });
    if (this.contextId !== undefined) {
      await this.command('Runtime.evaluate', {
        expression: `(${refocusDocsEditorIfIdle.toString()})()`,
        contextId: this.contextId,
        returnByValue: true,
      }).catch(() => undefined);
    }
    await this.command('Accessibility.disable').catch(() => undefined);
    await this.command('Accessibility.enable').catch(() => undefined);
  }

  async detach() {
    if (!this.attached) {
      this.heldKeys.clear();
      return;
    }
    try {
      await this.releaseHeldKeys().catch(() => undefined);
      await this.relaxFocus().catch(() => undefined);
      if (this.attached) await withDeadline(this.client.detach(), 3000, 'Chrome 未确认调试连接已释放。');
    } catch (error) {
      if (!(error instanceof Error && /not attached|detached/i.test(error.message))) {
        throw new TypingError('Chrome 未确认调试连接已释放。', 'transport');
      }
    }
    this.markDetached();
  }

  async read(): Promise<BodySnapshot> {
    const objectGroup = 'typing-body';
    try {
      const remote = await this.command<RemoteResult>('Runtime.evaluate', {
        expression: `(${findFocusedEditor.toString()})()`, contextId: this.contextId, objectGroup,
      });
      const objectId = remote.result?.objectId;
      if (remote.exceptionDetails || !objectId) throw new TypingError('当前焦点不在 Docs 的正文编辑框。', 'evidence');
      const options = { objectId, functionDeclaration: readLiveEditor.toString(), returnByValue: true };
      const first = parseRead(await this.command<RemoteResult>('Runtime.callFunctionOn', options));
      const { nodes } = await this.command<{ nodes: AXNode[] }>('Accessibility.getPartialAXTree', {
        objectId, fetchRelatives: false,
      });
      const ax = nodes[0];
      const editorNode = ax?.backendDOMNodeId;
      if (!ax || typeof editorNode !== 'number') throw new TypingError('Chrome 未提供正文编辑框的无障碍节点。', 'evidence');
      verifyAX(ax, first);
      const last = parseRead(await this.command<RemoteResult>('Runtime.callFunctionOn', options));
      if (first.text !== last.text || first.caret !== last.caret ||
          !sameCanvasPosition(first.canvasPosition, last.canvasPosition, 2) ||
          first.paragraphAXText !== last.paragraphAXText) {
        throw new TypingError('本次读取期间正文或光标发生了变化。', 'evidence', { transient: true });
      }
      return {
        text: last.text, caret: last.caret, editorNode, canvasPosition: last.canvasPosition,
        brailleParagraphs: Boolean(last.canvasPosition) && last.paragraphAXText !== undefined,
      };
    } finally {
      if (this.attached) await this.command('Runtime.releaseObjectGroup', { objectGroup }).catch(() => undefined);
    }
  }

  async dispatchKeyDown(keySpec: KeySpec): Promise<void> {
    await this.enqueue(async () => {
      if (this.heldKeys.has(keySpec.code)) {
        const previous = this.heldKeys.get(keySpec.code)!;
        this.heldKeys.delete(keySpec.code);
        await this.sendRawCommand('Input.dispatchKeyEvent', keyUpPayload(previous)).catch(() => undefined);
      }
      await this.sendRawCommand('Input.dispatchKeyEvent', keyDownPayload(keySpec));
      if (this.attached) {
        this.heldKeys.set(keySpec.code, keySpec);
      }
    });
  }

  async dispatchKeyUp(keySpec: KeySpec): Promise<void> {
    await this.enqueue(async () => {
      this.heldKeys.delete(keySpec.code);
      await this.sendRawCommand('Input.dispatchKeyEvent', keyUpPayload(keySpec));
    });
  }

  async dispatch(step: Step, acknowledged: () => void, beforeRelease: () => void) {
    const keySpec = keyParameters(step);
    await this.dispatchKeyDown(keySpec);
    acknowledged();
    beforeRelease();
    await this.dispatchKeyUp(keySpec);
  }

  private enqueue<T>(task: () => Promise<T>): Promise<T> {
    const run = this.commandQueue.then(task, task);
    this.commandQueue = run.catch(() => undefined);
    return run;
  }

  private async sendRawCommand<T = unknown>(method: string, params?: object): Promise<T> {
    if (!this.attached) throw new TypingError('Chrome 调试器已断开。', 'transport');
    try {
      return await withDeadline(this.client.sendCommand<T>(method, params), 2500,
        'Chrome 调试命令超时。');
    } catch (error) {
      if (error instanceof TypingError) throw error;
      if (error instanceof Error && /not attached|detached/i.test(error.message)) {
        this.markDetached();
        throw new TypingError('Chrome 调试器已断开。', 'transport');
      }
      throw new TypingError(`Chrome 未能执行 ${method}。`, 'transport');
    }
  }

  private command<T = unknown>(method: string, params?: object): Promise<T> {
    return this.enqueue(() => this.sendRawCommand<T>(method, params));
  }
}

interface LiveRead {
  text: string;
  caret: number;
  canvasPosition?: string;
  terminalFiller: boolean;
  paragraphAXText?: string;
}

const readProblems = {
  focus: '当前焦点不在 Docs 的正文编辑框。',
  mode: '当前画面有对话框、只读编辑框或非普通正文内容。',
  screenReader: '尚未找到 Docs 的屏幕阅读器菜单。',
  mirror: '当前焦点不在 Docs 屏幕阅读器的正文编辑框中。',
  canvasCaret: '未能核对正文页内的实际插入光标位置。',
  selection: '需要放在普通正文中的单个折叠光标。',
  structure: '当前编辑框的正文结构无法安全读回。',
  list: '当前光标位于列表项内或触发了自动列表。请按 Backspace 退出列表，或关闭 Docs 自动检测列表后再检查。',
  link: '当前光标位于链接内或读到了链接属性。请移出链接或核对 Docs 自动检测链接设置。',
  table: '当前光标位于表格单元格内，暂不支持直接写入表格。请将光标移到表格外的普通正文行再检查。',
};
type LiveReadProblem = { problem: keyof typeof readProblems };
export const CANVAS_CARET_ERROR_MESSAGE = readProblems.canvasCaret;

export function parseRead(remote: RemoteResult): LiveRead {
  const value = remote.result?.value as LiveRead | LiveReadProblem | null | undefined;
  if (remote.exceptionDetails || !value) throw new TypingError(NO_BODY, 'evidence');
  if ('problem' in value) {
    const kind = value.problem === 'list' || value.problem === 'link' ? 'conversion' : 'evidence';
    throw new TypingError(readProblems[value.problem], kind);
  }
  if (typeof value.text !== 'string' || value.text.length > MAX_BODY || !Number.isInteger(value.caret) ||
      value.caret < 0 || value.caret > value.text.length) throw new TypingError(NO_BODY, 'evidence');
  return value;
}

export function verifyAX(node: AXNode, observed: LiveRead): void {
  const property = (name: string) => node.properties?.find((item) => item.name === name)?.value.value;
  const editable = property('editable');
  const role = node.role?.value;
  if (property('focused') !== true) throw new TypingError('Chrome 的无障碍树未确认正文编辑框获得焦点。', 'evidence');
  if (node.ignored || property('readonly') === true || property('disabled') === true ||
      (editable !== 'richtext' && editable !== 'plaintext') ||
      (role !== 'textbox' && (observed.canvasPosition || role !== 'generic')) ||
      (observed.canvasPosition && property('multiline') !== true)) {
    throw new TypingError('Chrome 的无障碍树未确认这是可编辑的正文。', 'evidence');
  }
  const value = node.value?.value;
  if (value === observed.text || (observed.terminalFiller && value === observed.text + '\n') ||
      (observed.paragraphAXText !== undefined && value === observed.paragraphAXText) ||
      (value === undefined && observed.text === '')) return;
  throw new TypingError('Chrome 的无障碍正文和编辑框内的文本不一致。', 'evidence', { transient: true });
}

// These two functions run in an isolated world. They only resolve and sample the editor.
// Window focus, DOM, selections, and editor contents are left intact.
function findFocusedEditor(): HTMLElement | null {
  const editor = document.querySelector('.kix-appview-editor');
  const active = document.activeElement;
  if (!editor || !active) return null;
  if (active.matches('iframe.docs-texteventtarget-iframe')) {
    const frame = active as HTMLIFrameElement;
    return (frame.contentDocument?.activeElement as HTMLElement | null) ?? null;
  }
  return editor.contains(active) ? active as HTMLElement : null;
}

function refocusDocsEditorIfIdle(): boolean {
  const editor = document.querySelector('.kix-appview-editor');
  if (!editor) return false;
  const modal = Array.from(document.querySelectorAll('[role="dialog"],[aria-modal="true"]')).some((element) => {
    const styles = getComputedStyle(element);
    const rect = element.getBoundingClientRect();
    return styles.visibility === 'visible' && styles.display !== 'none' && styles.opacity !== '0' &&
      rect.width > 0 && rect.height > 0;
  });
  if (modal) return false;
  const active = document.activeElement;
  if (active !== null && active !== document.body && active !== document.documentElement &&
      !active.matches('iframe.docs-texteventtarget-iframe')) {
    return false;
  }
  const frame = document.querySelector<HTMLIFrameElement>('iframe.docs-texteventtarget-iframe');
  if (!frame) return false;
  if (active !== frame) frame.focus({ preventScroll: true });
  const doc = frame.contentDocument;
  if (!doc) return true;
  const innerActive = doc.activeElement;
  if (innerActive && innerActive !== doc.body && innerActive !== doc.documentElement) {
    return true;
  }
  const target = doc.body?.querySelector<HTMLElement>(':scope > [contenteditable="true"], :scope > textarea') ??
    (doc.body?.isContentEditable ? doc.body : null);
  target?.focus({ preventScroll: true });
  return true;
}

export function readLiveEditor(this: HTMLElement): LiveRead | LiveReadProblem {
  const owner = this.ownerDocument;
  const frame = owner.defaultView?.frameElement;
  const topDocument = frame?.ownerDocument ?? owner;
  const editor = topDocument.querySelector('.kix-appview-editor');
  if (!editor || !this.isConnected || owner.activeElement !== this) return { problem: 'focus' };
  if (frame && (topDocument.activeElement !== frame || !frame.matches('iframe.docs-texteventtarget-iframe'))) return { problem: 'focus' };
  if (!frame && !editor.contains(this)) return { problem: 'focus' };

  function visible(element: Element) {
    const styles = element.ownerDocument.defaultView?.getComputedStyle(element);
    const rect = element.getBoundingClientRect();
    const viewport = element.ownerDocument.defaultView;
    return styles?.visibility === 'visible' && styles.display !== 'none' && styles.opacity !== '0' && rect.width > 0 &&
      rect.height > 0 && rect.bottom > 0 && rect.right > 0 && rect.top < (viewport?.innerHeight ?? 0) &&
      rect.left < (viewport?.innerWidth ?? 0);
  }
  const barriers = '#docs-titlebar-mode-indicator-container .kix-titlebar-request-access-button,' +
    '.docs-toolbar-menu-button .docs-icon-acl-view-only,.docs-toolbar-menu-button .docs-icon-mode-suggesting,' +
    '.suggest-changes-top-colorbar,#docs-revisions-sidebar,[role="dialog"],[aria-modal="true"]';
  if (Array.from(topDocument.querySelectorAll(barriers)).some(visible) ||
      this.closest('[aria-readonly="true"],[aria-disabled="true"],[aria-hidden="true"],header,footer')) return { problem: 'mode' };
  if (this.closest('td,th,[role="cell"],table,[role="table"]')) return { problem: 'table' };

  const listControls = '#addChecklistButton,#addBulletButton,#addNumberedBulletButton';
  if (Array.from(topDocument.querySelectorAll(listControls)).some((button) =>
    button.matches('[aria-checked="true"],[aria-pressed="true"],.jfk-button-checked'))) return { problem: 'list' };

  const canvas = Boolean(frame && (!editor.contains(frame) || !visible(frame) || !visible(this)));
  let canvasPosition: string | undefined;
  if (canvas) {
    const accessibilityMenu = topDocument.getElementById('docs-screenreader-menu');
    const localCaret = topDocument.getElementById('kix-current-user-cursor-caret');
    if (!accessibilityMenu) return { problem: 'screenReader' };
    // Docs changes its optional ARIA description nodes across focus transitions. The focused body control
    // in the known input frame is checked against Chrome's actual editable, multiline AX node below.
    if (this.parentElement !== owner.body) return { problem: 'mirror' };
    if (Array.from(editor.querySelectorAll('.kix-selection-overlay')).some(visible)) return { problem: 'selection' };
    if (!localCaret || !editor.contains(localCaret)) return { problem: 'canvasCaret' };
    // Use the visual caret relative to the page so repositioning the Chrome window does not rebind the insertion point.
    const rect = localCaret.getBoundingClientRect();
    let left = rect.left;
    let top = rect.top;
    const caretStyle = topDocument.defaultView?.getComputedStyle(localCaret);
    const cursor = localCaret.parentElement;
    const cursorStyle = cursor ? topDocument.defaultView?.getComputedStyle(cursor) : undefined;
    const laidOut = caretStyle?.display !== 'none' && cursorStyle?.display !== 'none' &&
      rect.width > 0 && rect.height > 0;
    if (!laidOut) {
      // Docs hides its caret with display:none while browser UI has focus, keeping its coordinates on .kix-cursor.
      const overlay = cursor?.parentElement;
      const transform = cursor?.style.transform ?? '';
      const translation = /^translate\((-?\d+(?:\.\d+)?)(?:px)?,\s*(-?\d+(?:\.\d+)?)(?:px)?\)$/.exec(transform)
        ?? /^translate3d\((-?\d+(?:\.\d+)?)(?:px)?,\s*(-?\d+(?:\.\d+)?)(?:px)?,\s*0(?:px)?\)$/.exec(transform);
      const leftPx = /^(-?\d+(?:\.\d+)?)px$/.exec(cursor?.style.left ?? '');
      const topPx = /^(-?\d+(?:\.\d+)?)px$/.exec(cursor?.style.top ?? '');
      if (!cursor?.matches('.kix-cursor') || !overlay?.matches('.kix-appview-clipped-ui-elements-container') ||
          cursorStyle?.display !== 'none' || (!translation && !(leftPx && topPx))) {
        return { problem: 'canvasCaret' };
      }
      const origin = overlay.getBoundingClientRect();
      left = origin.left + Number(translation ? translation[1] : leftPx![1]);
      top = origin.top + Number(translation ? translation[2] : topPx![1]);
    }
    const viewport = topDocument.defaultView;
    if (left < 0 || top < 0 || left >= (viewport?.innerWidth ?? 0) || top >= (viewport?.innerHeight ?? 0)) return { problem: 'canvasCaret' };
    const pageSelector = '.kix-page, .kix-page-paginated';
    const all = Array.from(editor.querySelectorAll(pageSelector));
    const atCaret = all.filter((element) => {
      const page = element.getBoundingClientRect();
      return left >= page.left && left < page.right && top >= page.top && top < page.bottom;
    });
    const [page] = atCaret;
    if (!page?.parentElement || atCaret.length !== 1) return { problem: 'canvasCaret' };
    // Docs keeps hidden page containers for other document tabs in the same editor.
    const rendererIndex = (page as HTMLElement).style.zIndex;
    const pageIndex = page.matches('.kix-page-paginated') && page.parentElement.matches('.kix-rotatingtilemanager-content') &&
      /^\d+$/.test(rendererIndex)
      // The tiled renderer reuses its DOM nodes out of order when scrolling; z-index follows the physical page.
      ? Number(rendererIndex)
      : Array.from(page.parentElement.children).filter((element) => element.matches(pageSelector))
        .sort((first, second) => first.getBoundingClientRect().top - second.getBoundingClientRect().top).indexOf(page);
    const pageRect = page.getBoundingClientRect();
    canvasPosition = `${pageIndex}:${Math.round(left - pageRect.left)}:${Math.round(top - pageRect.top)}`;
  } else if (!visible(this)) return { problem: 'focus' };

  if (this.tagName === 'TEXTAREA') {
    const body = this as HTMLTextAreaElement;
    if (body.disabled || body.readOnly || body.selectionStart !== body.selectionEnd) return { problem: 'selection' };
    return { text: body.value, caret: body.selectionStart, canvasPosition, terminalFiller: false };
  }
  if (!this.isContentEditable) return { problem: 'structure' };
  const selection = owner.getSelection();
  if (!selection?.isCollapsed || selection.rangeCount !== 1 || !selection.anchorNode || !this.contains(selection.anchorNode)) {
    return { problem: 'selection' };
  }

  const { anchorNode, anchorOffset } = selection;
  const ancestorElements: Element[] = [];
  let cursor: Node | null = anchorNode;
  let activeBlock: Element | null = null;
  const cursorBlock = /^(DIV|P|H[1-6]|LI|TD|TH|BLOCKQUOTE)$/;
  while (cursor && cursor !== this) {
    if (cursor.nodeType === Node.ELEMENT_NODE) {
      const element = cursor as Element;
      ancestorElements.push(element);
      if (!activeBlock && cursorBlock.test(element.tagName)) activeBlock = element;
    }
    cursor = cursor.parentNode;
  }
  const activeScope: Element = activeBlock ?? this;
  const inCursorScope = (selector: string) =>
    ancestorElements.some((element) => element.matches(selector)) ||
    activeScope.matches(selector) ||
    Boolean(activeScope.querySelector(selector));

  if (inCursorScope('td,th,[role="cell"],table,[role="table"]')) return { problem: 'table' };
  if (inCursorScope('ol,ul,li,[role="list"],[role="listitem"]')) return { problem: 'list' };
  if (inCursorScope('a[href],[role="link"]')) return { problem: 'link' };

  const inline = /^(SPAN|B|STRONG|I|EM|U|S|FONT|SUB|SUP|A)$/;
  const block = /^(DIV|P|H[1-6]|LI)$/;
  const listContainer = /^(OL|UL)$/;
  const body = this;
  const topChildren = Array.from(body.children);
  const structuredBlocks = topChildren.length > 0 &&
    body.childNodes.length === topChildren.length &&
    topChildren.every((child) => /^(P|DIV|H[1-6]|OL|UL)$/.test(child.tagName));
  const brailleParagraphs = Boolean(canvasPosition) && structuredBlocks;
  let text = '';
  let renderedText = '';
  let caret = -1;
  let terminalFiller = false;
  let hasSoftWrap = false;
  let unsupported = false;

  function append(logical: string, rendered = logical) {
    text += logical;
    renderedText += rendered;
  }

  function breakLines(tagName: string): number {
    if (tagName === 'P') return 2;
    if (block.test(tagName) || listContainer.test(tagName)) return 1;
    return 0;
  }

  function isSoftWrap(marker: Element, parent: Node) {
    const run = parent as HTMLElement;
    const lineBreak = marker.lastChild as Element | null;
    return brailleParagraphs && marker.matches('span[contenteditable="false"]:not([aria-hidden="true"],[hidden])') &&
      run.matches('p > span[data-ri]') && run.parentElement?.parentElement === body &&
      run.style.whiteSpace === 'pre' && run.childNodes.length === 1 && marker.childNodes.length === 2 &&
      marker.firstChild?.nodeType === Node.TEXT_NODE && Array.from(marker.firstChild.nodeValue ?? '').length === 1 &&
      lineBreak?.matches?.('br[role="presentation"]') === true;
  }

  function walk(parent: Node) {
    if (parent.nodeType === Node.TEXT_NODE) {
      if (parent === anchorNode) caret = text.length + anchorOffset;
      append(parent.nodeValue ?? '');
      if (parent.nodeValue) terminalFiller = false;
      return;
    }
    let previousAfterBreak = 0;
    const children = Array.from(parent.childNodes);
    for (const [index, child] of children.entries()) {
      if (child.nodeType !== Node.TEXT_NODE && child.nodeType !== Node.ELEMENT_NODE) {
        unsupported = true;
        return;
      }
      const name = (child as Element).tagName ?? '';
      const isBlock = block.test(name);
      const isList = listContainer.test(name);
      const currBeforeBreak = breakLines(name);
      if (index > 0 && (previousAfterBreak > 0 || currBeforeBreak > 0)) {
        // The two sides of a paragraph break can share the same DOM element offset.
        if (parent === anchorNode && index === anchorOffset) unsupported = true;
        const breaks = Math.max(previousAfterBreak, currBeforeBreak);
        append('\n', structuredBlocks ? '\n'.repeat(breaks) : '\n');
        terminalFiller = false;
      }
      if (parent === anchorNode && index === anchorOffset) caret = text.length;
      if (name === 'SPAN' && isSoftWrap(child as Element, parent)) {
        // The end-of-line character belongs to the paragraph. The presentation break does not.
        const character = child.firstChild!.nodeValue!;
        if (child.contains(anchorNode)) {
          if (anchorNode === child.firstChild && anchorOffset >= 0 && anchorOffset <= character.length) {
            caret = text.length + anchorOffset;
          } else if (anchorNode === child && anchorOffset === 0) {
            caret = text.length;
          } else if (anchorNode === child && anchorOffset === 1) {
            caret = text.length + character.length;
          } else {
            unsupported = true;
          }
        }
        append(character, character + '\n');
        hasSoftWrap = true;
        terminalFiller = false;
      } else if (name === 'BR') {
        const filler = children.length === 1;
        if (filler && child === anchorNode && anchorOffset === 0) caret = text.length;
        if (!filler) append('\n');
        else if (structuredBlocks) append('', '\n');
        terminalFiller = filler;
      } else if (isList) {
        const el = child as Element;
        const listChildren = Array.from(el.childNodes);
        if (activeScope === el || activeScope.contains(el) || el.contains(anchorNode) ||
            el.matches('[contenteditable="false"],[aria-hidden="true"],[hidden]') ||
            listChildren.length === 0 ||
            listChildren.some((node) => node.nodeType !== Node.ELEMENT_NODE || (node as Element).tagName !== 'LI')) {
          unsupported = true;
        } else {
          walk(child);
        }
      } else if (isBlock || inline.test(name) || child.nodeType === Node.TEXT_NODE) {
        if (name === 'A' && (activeScope.contains(child) || child.contains(anchorNode))) {
          unsupported = true;
        } else if (name && (child as Element).matches('[contenteditable="false"],[aria-hidden="true"],[hidden]')) {
          unsupported = true;
        } else {
          walk(child);
        }
      } else {
        unsupported = true;
      }
      previousAfterBreak = currBeforeBreak;
    }
    if (parent === anchorNode && children.length === anchorOffset) caret = text.length;
  }

  walk(this);
  if (unsupported || caret < 0) return { problem: 'structure' };

  function collectLeafBlocks(nodes: Element[]): string[] {
    const lines: string[] = [];
    for (const child of nodes) {
      if (child.tagName === 'OL' || child.tagName === 'UL') {
        lines.push(...collectLeafBlocks(Array.from(child.children)));
      } else if ((child.tagName === 'DIV' || child.tagName === 'LI') &&
          Array.from(child.children).some((sub) => /^(P|DIV|H[1-6]|OL|UL)$/.test(sub.tagName))) {
        lines.push(...collectLeafBlocks(Array.from(child.children)));
      } else {
        lines.push(child.textContent ?? '');
      }
    }
    return lines;
  }

  // Chrome renders two breaks between <p> elements (and one between headings/list items) plus each empty block's <br> filler.
  // Use that AX representation only when the actual structured block nodes and rendered DOM both prove it.
  let paragraphAXText: string | undefined;
  if (structuredBlocks) {
    const paragraphs = collectLeafBlocks(topChildren);
    if (paragraphs.join('\n') === text && this.innerText === renderedText) paragraphAXText = renderedText;
  }
  if (hasSoftWrap && paragraphAXText === undefined) return { problem: 'structure' };
  return { text, caret, canvasPosition, terminalFiller, paragraphAXText };
}
