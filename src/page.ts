import { GUARD_PORT } from './shared.ts';
import type { PageState } from './shared.ts';

const scope = globalThis as typeof globalThis & { docsTypingPageInstalled?: boolean };
if (!scope.docsTypingPageInstalled) {
  scope.docsTypingPageInstalled = true;
  installPageObserver();
}

function installPageObserver() {
  const instance = crypto.randomUUID();
  const tabMarkers = new WeakMap<Element, string>();
  let activePort: chrome.runtime.Port | undefined;
  let activeCleanup: (() => void) | undefined;

  function readState(): PageState {
    const primary = document.querySelectorAll('.chapter-item-label-and-buttons-container[aria-selected="true"]');
    const selected = primary.length ? primary : document.querySelectorAll('.chapter-item[aria-selected="true"]');
    const marker = selected[0];
    let documentTabMarker = null;
    if (marker) {
      documentTabMarker = marker.closest('[data-tab-id]')?.getAttribute('data-tab-id') || tabMarkers.get(marker) || null;
      if (!documentTabMarker) {
        documentTabMarker = crypto.randomUUID();
        tabMarkers.set(marker, documentTabMarker);
      }
    }
    return {
      instance, url: location.href, documentTabMarker, ambiguousTab: selected.length > 1,
      visible: document.visibilityState === 'visible',
      guarded: activePort !== undefined && Boolean(document.getElementById('docs-typing-mvp-mask')),
    };
  }

  chrome.runtime.onMessage.addListener((request, sender, respond) => {
    if (sender.id === chrome.runtime.id && request?.type === 'typing-page-state') respond(readState());
  });

  chrome.runtime.onConnect.addListener((port) => {
    if (port.name !== GUARD_PORT || port.sender?.id !== chrome.runtime.id) return;
    port.onDisconnect.addListener(() => {
      if (activePort === port) {
        activeCleanup?.();
        activeCleanup = undefined;
        activePort = undefined;
      }
    });
    port.onMessage.addListener((message) => {
      if (message?.type !== 'arm' || message.instance !== instance) {
        port.postMessage({ type: 'unavailable', reason: 'instance' });
        return;
      }
      if (!document.documentElement) {
        port.postMessage({ type: 'unavailable', reason: 'transient' });
        return;
      }
      if (activePort && activePort !== port) {
        const stale = activePort;
        activePort = undefined;
        activeCleanup?.();
        activeCleanup = undefined;
        try {
          stale.disconnect();
        } catch {
          // Ignore disconnecting an already closed stale guard port.
        }
      }
      if (activePort !== port) {
        activePort = port;
        activeCleanup = installMask(port);
      }
      port.postMessage({ type: 'armed', state: readState() });
    });
  });
}

function installMask(port: chrome.runtime.Port): () => void {
  const mask = document.createElement('div');
  mask.id = 'docs-typing-mvp-mask';
  mask.setAttribute('aria-hidden', 'true');
  mask.style.cssText = 'all:initial!important;position:fixed!important;inset:0!important;display:block!important;' +
    'z-index:2147483647!important;pointer-events:auto!important;touch-action:none!important;' +
    'user-select:none!important;cursor:not-allowed!important;background:transparent!important';
  document.documentElement.append(mask);

  const listeners = new AbortController();
  const block = (event: Event) => {
    if (event.cancelable) event.preventDefault();
    event.stopImmediatePropagation();
  };
  const pointerEvents = [
    'pointerdown', 'pointerup', 'pointermove', 'pointercancel', 'mousedown', 'mouseup',
    'click', 'dblclick', 'auxclick', 'contextmenu', 'touchstart', 'touchmove', 'touchend',
    'selectstart', 'dragstart', 'dragover', 'drop', 'wheel',
  ];
  for (const event of pointerEvents) {
    window.addEventListener(event, block, { capture: true, passive: false, signal: listeners.signal });
  }
  const hidden = () => port.postMessage({ type: 'hidden' });
  const clean = () => {
    mask.remove();
    listeners.abort();
  };
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') hidden();
  }, { signal: listeners.signal });
  document.addEventListener('freeze', hidden, { signal: listeners.signal });
  window.addEventListener('pagehide', () => {
    clean();
    port.postMessage({ type: 'pagehide' });
  }, { signal: listeners.signal });
  return clean;
}
