import { changedDocumentTab, docsLocation, GUARD_PORT, loadingDocument, navigated, TypingError } from './shared.ts';
import type { Binding, PageState } from './shared.ts';

export function wait(ms: number, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    function done() {
      signal?.removeEventListener('abort', abort);
      resolve();
    }
    function abort() {
      clearTimeout(timer);
      reject(signal?.reason);
    }
    const timer = setTimeout(done, ms);
    signal?.addEventListener('abort', abort, { once: true });
  });
}

export async function retryEvidence<T>(read: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  const until = performance.now() + 1500;
  for (;;) {
    try {
      return await read();
    } catch (error) {
      if (!(error instanceof TypingError) || error.kind !== 'evidence' || performance.now() >= until) throw error;
      await wait(85, signal);
    }
  }
}

export async function withDeadline<T>(operation: Promise<T>, milliseconds: number, message: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([operation, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new TypingError(message, 'transport')), milliseconds);
    })]);
  } finally {
    clearTimeout(timer);
  }
}

export function samePage(first: Binding, current: Binding): boolean {
  return first.tabId === current.tabId && first.documentId === current.documentId &&
    first.fileId === current.fileId && first.documentTab === current.documentTab &&
    first.page.instance === current.page.instance && first.page.documentTabMarker === current.page.documentTabMarker;
}

interface TargetReadOptions {
  injectPageScript?: boolean;
  allowHiddenBeforeFocus?: boolean;
  allowMinimizedBeforeFocus?: boolean;
  expected?: Binding;
  navigationPending?: () => boolean;
}

export async function readTarget(tabId: number, options: TargetReadOptions = {}) {
  const tab = await chrome.tabs.get(tabId).catch(() => null);
  const { expected } = options;
  if (tab?.status === 'loading' || options.navigationPending?.()) throw loadingDocument;
  const doc = docsLocation(tab?.url);
  if (!tab || !doc) throw expected ? navigated : new TypingError('请选择一个已打开的 Google Docs 编辑页。', 'binding');
  const frame = await chrome.webNavigation.getFrame({ tabId, frameId: 0 }).catch(() => null);
  if (!frame?.documentId || frame.documentLifecycle !== 'active' || frame.errorOccurred) {
    throw new TypingError('Chrome 暂时无法确认顶层文档。请等页面稳定后重新核对。', 'evidence');
  }
  if (expected && (frame.documentId !== expected.documentId || doc.fileId !== expected.fileId)) throw navigated;
  if (expected && doc.documentTab !== expected.documentTab) throw changedDocumentTab;

  const window = await chrome.windows.get(tab.windowId).catch(() => null);
  if (!window || window.type !== 'normal') throw new TypingError('找不到原来的 Chrome 文档窗口。', 'binding');
  if (window.state === 'minimized' && !options.allowMinimizedBeforeFocus) {
    throw new TypingError('文档窗口已最小化。还原窗口后可以继续核对。', 'environment');
  }
  if (!tab.active || tab.discarded || tab.frozen) {
    throw new TypingError('文档标签页已隐藏或不再是该窗口的活动标签页。', 'environment');
  }

  const readPage = (): Promise<PageState | undefined> =>
    chrome.tabs.sendMessage(tabId, { type: 'typing-page-state' }, { documentId: frame.documentId });
  let page = await withDeadline(readPage(), 1200, '文档页面未响应。').catch(() => undefined);
  if (!page && options.injectPageScript) {
    await chrome.scripting.executeScript({ target: { tabId, documentIds: [frame.documentId] }, files: ['page.js'] }).catch(() => undefined);
    page = await withDeadline(readPage(), 1200, '文档页面未响应。').catch(() => undefined);
  }
  if (options.navigationPending?.()) throw loadingDocument;
  const pageDoc = docsLocation(page?.url);
  if (!page || !pageDoc || page.ambiguousTab) {
    throw new TypingError('暂时无法确认 Docs 当前分頁。请回到正文并重新核对。', 'evidence');
  }
  if (pageDoc.fileId !== doc.fileId) throw navigated;
  if (pageDoc.documentTab !== doc.documentTab || (expected && page.documentTabMarker !== expected.page.documentTabMarker)) throw changedDocumentTab;
  if (expected && page.instance !== expected.page.instance) throw navigated;
  if (!page.visible && !options.allowHiddenBeforeFocus) {
    throw new TypingError('文档页面当前隐藏。返回该标签页后可以继续核对。', 'environment');
  }
  const binding: Binding = { tabId, windowId: window.id ?? tab.windowId, ...doc, documentId: frame.documentId, page };
  return { binding, tab, window };
}

export class PageGuard {
  private port?: chrome.runtime.Port;
  get armed() { return this.port !== undefined; }

  async arm(binding: Binding, onFault: (error: TypingError) => void) {
    this.close();
    const port = chrome.tabs.connect(binding.tabId, { name: GUARD_PORT, documentId: binding.documentId });
    this.port = port;
    let armed = false;
    const ready = new Promise<void>((resolve, reject) => {
      port.onDisconnect.addListener(() => {
        // Chrome reports the reason through lastError even for a disappearing tab.
        void chrome.runtime.lastError;
        if (this.port !== port) return;
        this.port = undefined;
        const failure = new TypingError('页面保护连接已断开。需要重新核对原文档和光标。', 'transport');
        if (armed) onFault(failure);
        else reject(failure);
      });
      port.onMessage.addListener((message) => {
        if (this.port !== port) return;
        switch (message?.type) {
          case 'armed': {
            const state = message.state as PageState;
            const doc = docsLocation(state.url);
            if (state.instance !== binding.page.instance ||
                doc?.fileId !== binding.fileId || doc.documentTab !== binding.documentTab) {
              this.close();
              reject(new TypingError('未能在原文档页面启用防误触保护。', 'binding'));
              return;
            }
            if (state.ambiguousTab) {
              this.close();
              reject(new TypingError('暂时无法确认 Docs 当前分頁。请回到正文并重新核对。', 'evidence'));
              return;
            }
            if (state.documentTabMarker !== binding.page.documentTabMarker) {
              this.close();
              reject(new TypingError('未能在原文档页面启用防误触保护。', 'binding'));
              return;
            }
            if (!state.visible) {
              this.close();
              reject(new TypingError('文档页面当前隐藏。切回文档窗口后可以继续核对。', 'environment'));
              return;
            }
            if (!state.guarded) {
              this.close();
              reject(new TypingError('暂时未能启用防误触保护。切回文档窗口后可以重试。', 'environment'));
              return;
            }
            armed = true;
            resolve();
            break;
          }
          case 'unavailable':
            this.close();
            if (message?.reason === 'instance') {
              reject(new TypingError('未能启用防误触保护。', 'binding'));
            } else {
              reject(new TypingError('暂时未能启用防误触保护。切回文档窗口后可以重试。', 'environment'));
            }
            break;
          case 'hidden':
            onFault(new TypingError('文档页面进入隐藏或冻结状态。', 'environment'));
            break;
          case 'pagehide':
            onFault(navigated);
            break;
        }
      });
      port.postMessage({ type: 'arm', instance: binding.page.instance });
    });
    try {
      await withDeadline(ready, 1200, '防误触保护未响应。');
    } catch (error) {
      this.close();
      throw error;
    }
  }

  close() {
    const port = this.port;
    this.port = undefined;
    port?.disconnect();
  }
}
