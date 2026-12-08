import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { EXPECTED, PLAN, PRINTABLE_ASCII } from '../src/trajectory.ts';

// The URL is fulfilled locally, so none of these tests use a Google account or send keys to Docs.
const origin = 'https://docs.google.com/document/d/';
const initialText = 'Before | after';
const left = 'Before |';
const profile = await mkdtemp(join(tmpdir(), 'docs-typing-chrome-'));
const extension = fileURLToPath(new URL('../dist', import.meta.url));
const filter = process.env.DOCS_BROWSER_CASE?.toLowerCase();
const headless = process.env.DOCS_HEADLESS === '1';
let context;
let worker;
let panel;
let originalWindowId;
const failures = [];

try {
  context = await chromium.launchPersistentContext(profile, {
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    headless,
    ...(process.env.CHROMIUM_EXECUTABLE ? {} : { channel: 'chromium' }),
    chromiumSandbox: true,
    ignoreDefaultArgs: ['--disable-extensions', '--disable-background-timer-throttling',
      '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'],
    args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
  });
  const isExtensionWorker = (candidate) => /^chrome-extension:\/\/[^/]+\/background\.js$/.test(candidate.url());
  worker = context.serviceWorkers().find(isExtensionWorker) ?? await context.waitForEvent('serviceworker', {
    predicate: isExtensionWorker, timeout: 10000,
  });
  panel = await context.newPage();
  panel.on('pageerror', (error) => failures.push(error.message));
  await panel.goto(`chrome-extension://${new URL(worker.url()).host}/sidepanel.html`);
  await context.route('https://docs.google.com/**', (route) => route.abort());
  console.log(await worker.evaluate(() => navigator.userAgent));
  assert.equal(await panel.title(), 'TypeCadence');
  assert.equal(await panel.locator('#draft').inputValue(), '');
  assert.equal(await panel.locator('#sample').textContent(), '');
  originalWindowId = (await worker.evaluate(() => chrome.windows.getLastFocused())).id;
  await panel.evaluate(() => {
    window.progressEvents = [];
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area === 'session' && changes.typingPanelState?.newValue) window.progressEvents.push(changes.typingPanelState.newValue);
    });
  });

  await run('AX preflight blocks noncollapsed selection, hidden input and inaccessible text', async () => {
    const selected = await openFixture('selected');
    await selected.page.locator('#editor').evaluate((editor) => editor.setSelectionRange(0, 5));
    let status = await command('check', { tabId: selected.tab.id });
    assert.equal(status.phase, 'blocked');
    assert.equal(status.accessibilityHelp, true);
    await panel.locator('#accessibility-help').waitFor();
    assert.match(await panel.locator('#accessibility-help').textContent(), /屏幕阅读器和盲文支持/);
    assert(await panel.locator('#start').isDisabled());
    assert.equal((await command('start', { tabId: selected.tab.id })).phase, 'blocked');
    await assertReleased(selected);
    await selected.page.close();

    const inaccessible = await openFixture('inaccessible', { accessibilityMissing: true });
    status = await command('check', { tabId: inaccessible.tab.id });
    assert.equal(status.phase, 'blocked');
    assert.equal(status.accessibilityHelp, true);
    assert.equal(await countKeys(inaccessible), 0);
    await assertReleased(inaccessible);
    await inaccessible.page.close();

    const hiddenInput = await openFixture('hidden-input', { iframe: 'hidden' });
    status = await command('check', { tabId: hiddenInput.tab.id });
    assert.equal(status.phase, 'blocked');
    assert.equal(status.accessibilityHelp, true);
    await assertReleased(hiddenInput);
    await hiddenInput.page.close();
  });

  await run('startup rolls back the window if the checked caret moved', async () => {
    const fixture = await openFixture('rollback');
    assert.equal((await command('check', { tabId: fixture.tab.id })).phase, 'ready');
    await editor(fixture).evaluate((body) => body.setSelectionRange(0, 0));
    await command('start', { tabId: fixture.tab.id });
    assert.match((await phase('blocked')).message, /光标/);
    assert.equal((await tabByUrl(fixture.url)).windowId, fixture.tab.windowId);
    assert.equal(await countKeys(fixture), 0);
    await assertReleased(fixture);
    await fixture.page.close();
  });

  await run('native Chrome side panel checks, starts, pauses, resumes and stops', async () => {
    const fixture = await openFixture('side-panel');
    await panel.bringToFront();
    await panel.evaluate((windowId) => {
      const trigger = document.createElement('button');
      trigger.id = 'open-native-panel';
      trigger.textContent = 'Open native panel for browser test';
      trigger.onclick = () => { window.openedNativePanel = chrome.sidePanel.open({ windowId }); };
      document.body.append(trigger);
    }, fixture.tab.windowId);
    await panel.locator('#open-native-panel').click();
    await panel.evaluate(() => window.openedNativePanel);
    await panel.locator('#open-native-panel').evaluate((trigger) => trigger.remove());
    await fixture.page.bringToFront();
    const contexts = await panel.waitForFunction((url) => chrome.runtime.getContexts({ contextTypes: ['SIDE_PANEL'] })
      .then((contexts) => contexts.find((item) => item.documentUrl === url) ?? null), chromeExtensionPanelUrl(), { timeout: 4000 });
    assert.equal((await contexts.jsonValue()).documentUrl, chromeExtensionPanelUrl());

    await clickNativePanel('review-preferences');
    await clickNativePanel('fixture');
    await clickNativePanel('check');
    await phase('ready');
    await clickNativePanel('start');
    await phase('running');
    await clickNativePanel('pause');
    assert.match((await phase('paused', 'reconcile')).message, /已暂停/);
    await clickNativePanel('resume');
    await phase('running');
    await clickNativePanel('stop');
    await phase('stopped');
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('draft edits invalidate preflight and unsupported keys never reach the document', async () => {
    const fixture = await openFixture('draft-preflight');
    const changed = (text, revision) => ({ draft: { text, revision, fixture: false } });
    const original = changed('Ready', 'original');
    assert.equal((await command('check', { tabId: fixture.tab.id, ...original, preferencesReviewed: false })).phase, 'blocked');
    const rejected = await command('check', { tabId: fixture.tab.id, ...changed('Ok\r\n🙂', 'invalid') });
    assert.equal(rejected.phase, 'blocked');
    assert.match(rejected.message, /第 2 段第 1 个字符 U\+1F642/);
    assert.equal((await command('check', { tabId: fixture.tab.id, ...original })).phase, 'ready');
    await command('edit', changed('Changed', 'edited'));
    assert.equal((await command('start', { tabId: fixture.tab.id, ...original })).phase, 'idle');
    assert.equal(await countKeys(fixture), 0);
    await assertReleased(fixture);
    await fixture.page.close();
  });

  await run('all printable ASCII, CRLF, empty paragraphs and trailing spaces use the custom entry', async () => {
    const fixture = await openFixture('all-ascii', { empty: true });
    const expected = `${PRINTABLE_ASCII}\n\n"Straight" 'single' -- (c) \n1. Next\nhttps://example.com  `;
    const draft = { text: expected.replaceAll('\n', '\r\n'), fixture: false, linear: true, seed: 2, revision: 'all-ascii' };
    try {
      await command('setRhythmSettings', { settings: { engine: 'onnx', targetWpm: 120, taskMode: 'copy' } });
      await startFixture(fixture, draft);
      const result = await phase('complete', 'reconcile');
      assert.equal(result.activeRhythmEngine, 'onnx', JSON.stringify(result));
      assert.equal(result.rhythmFallbackReason, null);
      assert.equal(result.sent, expected.length, JSON.stringify(result));
      assert.equal(result.confirmed, expected.length);
      assert.equal(await editor(fixture).inputValue(), expected);
      assert.deepEqual(await editor(fixture).evaluate((body) => body.ownerDocument.defaultView.keys.map(({ key }) => key)),
        [...expected].map((key) => key === '\n' ? 'Enter' : key));
      await assertReleased(fixture);
      await finishFixture(fixture);
    } finally {
      await command('setRhythmSettings', { settings: { engine: 'onnx', targetWpm: 72, taskMode: 'compose' } });
    }
  });

  await run('an automatic link keeps the same text and still pauses before the next key', async () => withHeuristic(async () => {
    const fixture = await openFixture('autolink', { empty: true, editable: true, convertToLink: true });
    const text = 'example.com Next';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'autolink' });
    const result = await phase('reconcile');
    assert.equal(result.sent, 'example.com '.length);
    assert.equal(result.confirmed, 'example.'.length);
    assert.match(result.message, /链接属性/);
    assert.equal(await editor(fixture).locator('a').getAttribute('href'), 'https://example.com/');
    await stableKeys(fixture);
    await command('stop');
    await phase('stopped');
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('a focused same-origin editor frame provides live AX text and caret through Enter', async () => {
    const fixture = await openFixture('frame', { iframe: 'visible', editable: true });
    await startFixture(fixture);
    const final = await phase('complete');
    assert.equal(final.confirmed, PLAN.length);
    assert.equal(await editor(fixture).innerText(), `${left}${EXPECTED} after`);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('an offscreen Docs accessibility editor can start empty when the side panel hides its canvas caret', async () => {
    const fixture = await openFixture('canvas-readback', { iframe: 'canvas', editable: true, empty: true });
    await startFixture(fixture);
    const result = await phase('complete', 'reconcile');
    const body = await editor(fixture).evaluate((element) => ({ html: element.innerHTML, text: element.innerText }));
    assert.equal(result.confirmed, PLAN.length, JSON.stringify({ result, body }));
    assert.equal(await editor(fixture).innerText(), EXPECTED);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('an offscreen Docs mirror with an unchanged visual caret leaves the first key unconfirmed', async () => {
    const fixture = await openFixture('canvas-stale-caret', { iframe: 'canvas', editable: true, empty: true, stickyCaret: true });
    await startFixture(fixture);
    const pending = await phase('reconcile');
    assert.equal(pending.sent, 4);
    assert.equal(pending.confirmed, 0);
    assert.equal(pending.retries, 0);
    assert.equal(await countKeys(fixture), 4);
    await stableKeys(fixture);
    await command('stop');
    await phase('stopped');
    await finishFixture(fixture);
  });

  await run('Docs Braille paragraph layout separates one body break from Chrome AX spacing', async () => {
    const fixture = await openFixture('braille-paragraphs', { iframe: 'canvas', editable: true, brailleParagraphs: true, suppress: 'T' });
    assert.equal(await editor(fixture).innerText(), `${initialText}\n\n\n`);
    await startFixture(fixture);
    const pending = await phase('reconcile');
    assert.equal(pending.sent, 4);
    assert.equal(pending.confirmed, 0);
    await command('stop');
    await phase('stopped');
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Docs Braille trailing spaces confirm through Enter and prefix deletion', async () => {
    const fixture = await openFixture('braille-spaces', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, collapseWhitespace: true,
    });
    await startFixture(fixture);
    const result = await phase('complete', 'reconcile');
    const samples = await editor(fixture).evaluate((body) => body.ownerDocument.defaultView.bodySamples);
    assert.equal(samples[10], `${initialText}\nTest\nThe\u00a0`);
    assert.equal(result.phase, 'complete', JSON.stringify({ result, samples }));
    assert.equal(result.sent, PLAN.length);
    assert.equal(result.confirmed, PLAN.length);
    assert.deepEqual(samples.slice(14, 21).map((text) => text.split('\n').at(-1).replace(/\u00a0$/, ' ')),
      ['The pl', 'The p', 'The ', 'The', 'Th', 'T', '']);
    assert.equal(samples.at(-1), `${initialText}\n${EXPECTED}`);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Docs Braille soft wraps preserve the space and allow the run to continue', async () => {
    const fixture = await openFixture('braille-soft-wrap', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, collapseWhitespace: true, brailleWrap: true,
    });
    await startFixture(fixture);
    const result = await phase('complete', 'reconcile');
    const body = await editor(fixture).evaluate((element) => ({
      firstLine: element.firstElementChild.innerText,
      paragraphs: Array.from(element.children, (paragraph) => paragraph.textContent),
    }));
    assert.equal(body.firstLine, 'Before | \nafter');
    assert.equal(result.sent, PLAN.length, JSON.stringify({ result, body }));
    assert.equal(result.confirmed, PLAN.length);
    assert.deepEqual(body.paragraphs, [initialText, ...EXPECTED.split('\n')]);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Docs Braille preserves punctuation at a soft wrap and consecutive empty paragraphs', async () => {
    const fixture = await openFixture('braille-punctuation-wrap', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, collapseWhitespace: true, brailleWrap: '?',
      initialText: 'Before |?after',
    });
    const text = 'First\n\nLast';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'punctuation-wrap' });
    assert.equal((await phase('complete')).confirmed, text.length);
    const paragraphs = await editor(fixture).evaluate((element) => Array.from(element.children, (p) => p.textContent));
    assert.deepEqual(paragraphs, ['Before |?after', 'First', '', 'Last']);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('crossing a page with a unique clipped mirror proves continuity through a manual pause', async () => {
    const fixture = await openFixture('clipped-unique', { iframe: 'canvas', editable: true, brailleParagraphs: true, cropAt: 25 });
    const text = 'An identifiable sequence crosses the page.';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'unique-clip' });
    await panel.evaluate(() => new Promise((resolve) => {
      const observe = ({ typingPanelState }) => {
        if (!typingPanelState?.newValue?.diagnostics.some(({ event }) => event === '正文光标跨页')) return;
        chrome.storage.onChanged.removeListener(observe);
        resolve();
      };
      chrome.storage.onChanged.addListener(observe);
    }));
    await command('pause');
    await phase('paused', 'reconcile');
    await stableKeys(fixture);
    await command('resume');
    const final = await phase('complete');
    assert.equal(final.sent, text.length);
    assert.equal(final.confirmed, text.length);
    assert(final.diagnostics.some((item) => item.event === '正文光标跨页' && item.page === 2));
    assert(final.diagnostics.some((item) => item.event === '读回裁剪，重叠唯一'));
    assert.equal(await editor(fixture).innerText(), text);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('repeated overlap at a page crossing leaves the actual last key pending', async () => withHeuristic(async () => {
    const fixture = await openFixture('clipped-repeated', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, cropAt: 33, repeatedCrop: true,
    });
    const text = 'ABCDEFGHIJKLMNOP'.repeat(2) + 'x then more';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'repeated-clip' });
    const result = await phase('reconcile');
    assert.equal(result.sent, 34);
    assert.equal(result.confirmed, 32);
    assert.equal(await editor(fixture).innerText(), 'ABCDEFGHIJKLMNOPx ');
    await command('resume');
    assert.equal((await phase('reconcile')).sent, 34);
    assert.equal(await countKeys(fixture), 34);
    await command('stop');
    await phase('stopped');
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('full trajectory, background window, pointer shield, dual progress and exact tab return', async () => {
    const fixture = await openFixture('complete');
    await startFixture(fixture);
    const standalone = await tabByUrl(fixture.url);
    assert.notEqual(standalone.windowId, fixture.tab.windowId);
    assert.equal(standalone.id, fixture.tab.id);
    const mask = fixture.page.locator('#docs-typing-mvp-mask');
    await mask.waitFor();
    const coordinates = await fixture.page.locator('#outside').boundingBox();
    await fixture.page.mouse.click(coordinates.x + 10, coordinates.y + 10);
    await fixture.page.mouse.move(coordinates.x + 10, coordinates.y + 10);
    await fixture.page.mouse.down();
    await fixture.page.mouse.move(coordinates.x + 20, coordinates.y + 40, { steps: 4 });
    await fixture.page.mouse.up();
    assert.equal(await fixture.page.evaluate(() => window.outsideClicks), 0);
    assert.equal(await fixture.page.evaluate(() => document.activeElement.id), 'editor');

    const otherWindow = await worker.evaluate(() => chrome.windows.create({ url: 'about:blank', focused: true }));
    assert.notEqual(otherWindow.id, standalone.windowId);
    await panel.waitForFunction(async ([documentWindow, foregroundWindow]) => {
      const doc = await chrome.windows.get(documentWindow);
      const foreground = await chrome.windows.get(foregroundWindow);
      return foreground.focused && !doc.focused;
    }, [standalone.windowId, otherWindow.id], { polling: 50, timeout: 3000 });
    const final = await phase('complete');
    assert.equal(final.sent, PLAN.length);
    assert.equal(final.confirmed, PLAN.length);
    assert.equal(await fixture.page.locator('#editor').inputValue(), `${left}${EXPECTED} after`);
    const keys = await fixture.page.evaluate(() => window.keys.map(({ key }) => key));
    assert.deepEqual(keys, PLAN.map((step) => step.kind === 'character' ? step.character : step.kind === 'enter' ? 'Enter' : 'Backspace'));
    assert(await panel.evaluate(() => window.progressEvents.some((state) => state.sent > state.confirmed)));
    assert.equal((await browserWindow(otherWindow.id)).focused, true);
    await assertReleased(fixture);
    assert.equal(final.canReturn, true);
    const returned = await command('return');
    assert.equal(returned.canReturn, false);
    const restored = await tabByUrl(fixture.url);
    assert.equal(restored.id, fixture.tab.id);
    assert.equal(restored.windowId, fixture.tab.windowId);
    assert.equal(restored.index, fixture.tab.index);
    await worker.evaluate((id) => chrome.windows.remove(id), otherWindow.id);
    await fixture.page.close();
  });

  await run('verified retry recovers one dropped key and counts it separately from progress', async () => withHeuristic(async () => {
    const fixture = await openFixture('retry-once', { dropOnce: 'B' });
    const text = 'ABC';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'retry-once' });
    const final = await phase('complete');
    assert.deepEqual([final.sent, final.confirmed, final.retries], [3, 3, 1]);
    assert.equal(await editor(fixture).inputValue(), left + text + ' after');
    const keys = await fixture.page.evaluate(() => window.keys);
    assert.deepEqual(keys.map(({ key }) => key), ['A', 'B', 'C', 'Backspace', 'B', 'C']);
    assert(keys[3].time - keys[2].time >= 250, 'Self-healing must wait ~280ms reaction delay before backspace');
    assert(final.diagnostics.some(({ event, detail, retries }) =>
      event === '证实未落地，补发一次' && detail === '第 1-3 键' && retries === 1));
    assert(final.diagnostics.some(({ event }) => event === '补发键已确认'));
    await panel.waitForFunction(() => document.getElementById('retries')?.value === '1');
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('verified retry stops after one unsuccessful extra backspace and resume cannot replay it again', async () => {
    const fixture = await openFixture('uncertain', { suppress: 'Backspace' });
    await startFixture(fixture);
    const mismatch = await phase('reconcile');
    assert.equal(mismatch.sent, 5);
    assert.equal(mismatch.confirmed, 4);
    assert.equal(mismatch.retries, 1);
    assert.match(mismatch.message, /已补发一次/);
    assert.equal(await fixture.page.locator('#editor').inputValue(), `${left}Tesr after`);
    assert.equal(await countKeys(fixture), 6);
    await fixture.page.locator('#docs-typing-mvp-mask').waitFor({ state: 'detached' });
    await command('resume');
    assert.equal((await phase('reconcile')).retries, 1);
    assert.equal(await countKeys(fixture), 6);
    await command('stop');
    assert.match((await phase('stopped')).message, /待核对/);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('verified retry is forbidden after a caret move or a temporary text change', async () => withHeuristic(async () => {
    const scenarios = {
      'retry-caret-change': { moveCaretOn: 'B' },
      'retry-text-change': { changeBodyOn: 'B' },
    };
    for (const [name, config] of Object.entries(scenarios)) {
      const fixture = await openFixture(name, config);
      const text = 'ABC';
      await startFixture(fixture, { text, fixture: false, linear: true, revision: name });
      const pending = await phase('reconcile');
      assert.deepEqual([pending.sent, pending.confirmed, pending.retries], [3, 0, 0]);
      await command('resume');
      assert.equal((await phase('reconcile')).retries, 0);
      assert.equal(await countKeys(fixture), 3);
      await command('stop');
      await phase('stopped');
      await assertReleased(fixture);
      await finishFixture(fixture);
    }
  }));

  await run('verified retry is skipped if the original key lands during the extra reads', async () => withHeuristic(async () => {
    const fixture = await openFixture('retry-late', { pauseInputOn: 'B' });
    const text = 'AB';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'retry-late' });
    const final = await phase('complete');
    assert.deepEqual([final.sent, final.confirmed, final.retries], [2, 2, 0]);
    assert.equal(await countKeys(fixture), 2);
    assert.equal(await editor(fixture).inputValue(), left + text + ' after');
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('cropped Braille self-heals once while unreadable readbacks never retry', async () => withHeuristic(async () => {
    const clipped = await openFixture('retry-clipped', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, cropAt: 25, suppress: 'X',
    });
    const clippedPrefix = 'An identifiable sequence crosses the page.';
    await startFixture(clipped, { text: clippedPrefix + 'XZ', fixture: false, linear: true, revision: 'retry-clipped' });
    const clippedPending = await phase('reconcile');
    assert.deepEqual([clippedPending.sent, clippedPending.confirmed, clippedPending.retries],
      [clippedPrefix.length + 2, clippedPrefix.length, 1]);
    await command('resume');
    assert.equal((await phase('reconcile')).retries, 1);
    await command('stop');
    await phase('stopped');
    await assertReleased(clipped);
    await finishFixture(clipped);

    const unreadable = await openFixture('retry-unreadable', { hideAfter: 'X', suppress: 'X' });
    await startFixture(unreadable, { text: 'AXZ', fixture: false, linear: true, revision: 'retry-unreadable' });
    const pending = await phase('reconcile');
    assert.deepEqual([pending.sent, pending.confirmed, pending.retries], [3, 0, 0]);
    await editor(unreadable).evaluate((body) => body.removeAttribute('aria-hidden'));
    await command('resume');
    assert.equal((await phase('reconcile')).retries, 0);
    assert.equal(await countKeys(unreadable), 3);
    await command('stop');
    await phase('stopped');
    await assertReleased(unreadable);
    await finishFixture(unreadable);
  }));

  await run('loss of final readback leaves the entire result pending', async () => {
    const fixture = await openFixture('final-pending', { hideAfter: '.' });
    await startFixture(fixture);
    const mismatch = await phase('reconcile');
    assert.equal(mismatch.sent, PLAN.length);
    assert.equal(mismatch.confirmed, PLAN.length - 'clear.'.length);
    assert.equal(mismatch.retries, 0);
    assert.match(mismatch.message, /整段正文待核对/);
    assert.equal(await fixture.page.locator('#editor').inputValue(), `${left}${EXPECTED} after`);
    await fixture.page.locator('#editor').evaluate((editor) => editor.removeAttribute('aria-hidden'));
    await command('resume');
    assert.equal((await phase('complete')).confirmed, PLAN.length);
    assert.equal(await countKeys(fixture), PLAN.length);
    await finishFixture(fixture);
  });

  await run('opt-in window blur pauses, then focus and resume continue', async () => {
    const fixture = await openFixture('blur');
    await command('setPauseOnBlur', { value: true });
    await startFixture(fixture);
    const standalone = await tabByUrl(fixture.url);
    const otherWindow = await worker.evaluate(() => chrome.windows.create({ url: 'about:blank', focused: true }));
    const paused = await phase('paused', 'reconcile');
    assert.match(paused.message, /失焦/);
    await stableKeys(fixture);
    await worker.evaluate((id) => chrome.windows.update(id, { focused: true }), standalone.windowId);
    await command('resume');
    assert.equal((await phase('complete')).confirmed, PLAN.length);
    await command('setPauseOnBlur', { value: false });
    await worker.evaluate((id) => chrome.windows.remove(id), otherWindow.id);
    await finishFixture(fixture);
  });

  await run('window minimize pauses with default settings', async () => {
    const fixture = await openFixture('minimize');
    await startFixture(fixture);
    const standalone = await tabByUrl(fixture.url);
    const reported = await worker.evaluate((id) => chrome.windows.update(id, { state: 'minimized' }), standalone.windowId);
    if (reported?.state !== 'minimized') {
      const protocol = await context.newCDPSession(fixture.page);
      const { windowId } = await protocol.send('Browser.getWindowForTarget');
      await protocol.send('Browser.setWindowBounds', { windowId, bounds: { windowState: 'minimized' } });
      await protocol.detach();
    }
    await wait(250);
    const minimized = (await browserWindow(standalone.windowId)).state === 'minimized';
    if (minimized) {
      assert.match((await phase('paused', 'reconcile')).message, /最小化|隐藏/);
      await stableKeys(fixture);
      await worker.evaluate((id) => chrome.windows.update(id, { state: 'normal', focused: true }), standalone.windowId);
      await command('resume');
      await phase('running');
    }
    await command('stop');
    await phase('stopped');
    await finishFixture(fixture);
    if (!minimized && !headless) return 'Chrome did not set a native minimized state. Repeat with DOCS_HEADLESS=1.';
    assert(minimized, 'Chrome did not minimize the test window');
  });

  await run('same-window tab switch pauses with default settings', async () => {
    const fixture = await openFixture('tab-switch');
    await startFixture(fixture);
    const standalone = await tabByUrl(fixture.url);
    const otherTab = await worker.evaluate((id) => chrome.tabs.create({ windowId: id, active: true, url: 'about:blank' }), standalone.windowId);
    assert.match((await phase('paused', 'reconcile')).message, /切到其他|隐藏/);
    await stableKeys(fixture);
    await worker.evaluate((id) => chrome.tabs.remove(id), otherTab.id);
    await command('stop');
    await phase('stopped');
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Docs tab navigation invalidates the binding without writing to the new page', async () => {
    const fixture = await openFixture('navigation');
    await startFixture(fixture);
    await fixture.page.evaluate(() => {
      const next = new URL(location.href);
      next.searchParams.set('tab', 't.different');
      history.pushState({}, '', next);
    });
    const paused = await phase('paused', 'reconcile');
    assert.equal(paused.canResume, false);
    await stableKeys(fixture);
    await assertReleased(fixture);
    await command('stop');
    await phase('stopped');
    await finishFixture(fixture);
  });

  await run('temporary loading after five confirmed keys resumes with the same top document and no duplicate keys', async () => {
    const fixture = await openFixture('transient-load');
    const pendingUrl = 'https://docs.google.com/document/non-committing-request';
    let finishLoad;
    const request = new Promise((resolve) => { finishLoad = resolve; });
    await fixture.page.route(pendingUrl, async (route) => {
      await request;
      await route.fulfill({ status: 204 });
    });
    await startFixture(fixture);
    await panel.evaluate(() => new Promise((resolve) => {
      const read = (state) => {
        if (state?.confirmed !== 5) return;
        chrome.storage.onChanged.removeListener(advance);
        resolve();
      };
      const advance = (changes) => read(changes.typingPanelState?.newValue);
      chrome.storage.onChanged.addListener(advance);
      void chrome.storage.session.get('typingPanelState').then(({ typingPanelState }) => read(typingPanelState));
    }));
    const opening = fixture.page.goto(pendingUrl).catch(() => undefined);
    try {
      const loading = await phase('loading');
      const event = loading.diagnostics.find((entry) => entry.event === '顶层导航开始');
      assert(event, JSON.stringify(loading));
      assert.equal(event.confirmed, 5, JSON.stringify(loading));
      assert.equal(event.sent, 5);
      assert.equal(event.stage, '派发前');
      assert.equal(event.guarded, true);
      await wait(380);
      assert.equal((await command('state')).sent, 5);
    } finally {
      finishLoad();
      await opening;
    }
    const final = await phase('complete');
    assert.equal(final.sent, PLAN.length);
    assert.equal(final.confirmed, PLAN.length);
    assert.equal(await countKeys(fixture), PLAN.length);
    assert.equal(await editor(fixture).inputValue(), left + EXPECTED + ' after');
    assert(!final.diagnostics.some(({ event }) => event === '顶层导航提交'));
    assert.equal(new Set(final.diagnostics.map(({ documentId }) => documentId)).size, 1);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('temporary loading during confirmation reconciles the dispatched key without sending it again', async () => {
    const fixture = await openFixture('pending-load', { hideAfter: 'T' });
    const url = 'https://docs.google.com/document/pending-key-request';
    let finishLoad;
    const request = new Promise((resolve) => { finishLoad = resolve; });
    await fixture.page.route(url, async (route) => {
      await request;
      await route.fulfill({ status: 204 });
    });
    const text = 'Test';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'pending-load' });
    await editor(fixture).locator('xpath=self::*[@aria-hidden="true"]').waitFor({ state: 'attached' });
    const opening = fixture.page.goto(url).catch(() => undefined);
    try {
      const loading = await phase('loading');
      const event = loading.diagnostics.find((entry) => entry.event === '顶层导航开始');
      assert(event, JSON.stringify(loading));
      assert(event.sent >= 1 && event.sent <= 4, JSON.stringify(event));
      assert.equal(event.confirmed, 0);
      assert.equal(event.stage, '确认中');
    } finally {
      finishLoad();
      await opening;
    }
    await editor(fixture).evaluate((body) => body.removeAttribute('aria-hidden'));
    const final = await phase('complete');
    assert.equal(final.sent, text.length);
    assert.equal(final.confirmed, text.length);
    assert.equal(await countKeys(fixture), text.length);
    assert.equal(await editor(fixture).inputValue(), left + text + ' after');
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('a same-address reload creates a new Chrome document and invalidates the binding', async () => {
    const fixture = await openFixture('same-address-reload');
    await startFixture(fixture);
    await fixture.page.reload();
    const paused = await phase('paused', 'reconcile');
    assert.equal(paused.canResume, false);
    const commit = paused.diagnostics.find(({ event }) => event === '顶层导航提交');
    assert(commit && !commit.detail.startsWith(commit.documentId), JSON.stringify(paused));
    await stableKeys(fixture);
    assert.equal(await countKeys(fixture), 0);
    await assertReleased(fixture);
    await command('stop');
    await phase('stopped');
    await finishFixture(fixture);
  });

  await run('a full page navigation cannot inherit the previous editor or shield', async () => {
    const fixture = await openFixture('navigate-from');
    await startFixture(fixture);
    const destination = `${origin}navigate-to/edit?tab=t.0`;
    await fixture.page.route(destination, (route) => route.fulfill({ contentType: 'text/html', body: fixtureHtml({}) }));
    await fixture.page.goto(destination);
    assert.equal((await phase('paused', 'reconcile')).canResume, false);
    await stableKeys(fixture);
    assert.equal(await countKeys(fixture), 0);
    await assertReleased(fixture);
    await command('stop');
    await phase('stopped');
    await finishFixture(fixture);
  });

  await run('a lost Chrome debugger connection pauses and removes the shield', async () => {
    const fixture = await openFixture('detach');
    await startFixture(fixture);
    await worker.evaluate((tabId) => chrome.debugger.detach({ tabId }), fixture.tab.id);
    const paused = await phase('paused', 'reconcile');
    assert.match(paused.message, /调试器已断开/);
    await stableKeys(fixture);
    await assertReleased(fixture);
    await command('resume');
    assert.equal((await phase('complete')).confirmed, PLAN.length);
    await finishFixture(fixture);
  });

  await run('a mid-batch debugger detach resumes and finishes without getting stuck', async () => {
    const fixture = await openFixture('detach-mid-batch');
    await startFixture(fixture);
    await editor(fixture).evaluate((body) => new Promise((resolve) => {
      const check = () => {
        if (body.ownerDocument.defaultView.keys.length >= 2) resolve();
        else setTimeout(check, 15);
      };
      check();
    }));
    await worker.evaluate((tabId) => chrome.debugger.detach({ tabId }), fixture.tab.id);
    const paused = await phase('paused', 'reconcile');
    assert.match(paused.message, /调试器已断开/);
    await assertReleased(fixture);
    await command('resume');
    const final = await phase('complete');
    assert.equal(final.confirmed, PLAN.length);
    assert.equal(await editor(fixture).inputValue(), `${left}${EXPECTED} after`);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Chrome emits an external debugger detach when the document tab closes', async () => {
    const fixture = await openFixture('tab-closed');
    await startFixture(fixture);
    await worker.evaluate((tabId) => {
      globalThis.observedDetach = null;
      const record = (source, reason) => {
        if (source.tabId === tabId) {
          globalThis.observedDetach = reason;
          chrome.debugger.onDetach.removeListener(record);
        }
      };
      chrome.debugger.onDetach.addListener(record);
    }, fixture.tab.id);
    await fixture.page.close();
    const paused = await phase('paused', 'reconcile');
    assert.equal(paused.canResume, false);
    assert.equal(await worker.evaluate(() => globalThis.observedDetach), 'target_closed');
    await command('stop');
    assert.equal((await phase('stopped')).canReturn, false);
  });

  await run('cropped Braille self-heals a mid-batch dropped key when overlap is unique', async () => withHeuristic(async () => {
    const fixture = await openFixture('braille-heal', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, cropAt: 31, dropOnce: 'u', empty: true,
    });
    const text = 'Alpha bravo charlie delta echo quilt';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'braille-heal' });
    const final = await phase('complete');
    assert.equal(final.retries, 1);
    assert.equal(final.confirmed, text.length);
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('rollover overlaps lowercase bursts without Shift crosstalk on case transitions', async () => {
    const fixture = await openFixture('rollover-shift', { empty: true });
    const text = 'The the';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'rollover-shift' });
    const final = await phase('complete');
    assert.equal(final.confirmed, text.length);
    const events = await fixture.page.evaluate(() => window.keyEvents);
    const downT = events.findIndex((e) => e.type === 'keydown' && e.key === 'T');
    const upT = events.findIndex((e) => e.type === 'keyup' && e.key === 'T');
    const downH = events.findIndex((e) => e.type === 'keydown' && e.key === 'h');
    assert(downT !== -1 && upT > downT && downH > upT, 'Shift-T must release before lowercase h');
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('Braille mirror matches converted smart quotes inside inserted text', async () => {
    const fixture = await openFixture('braille-smart-quotes', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, smartQuotes: true, empty: true,
    });
    const text = '"Hello" \'ok\'';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'smart-quotes' });
    const final = await phase('complete');
    assert.equal(final.confirmed, text.length);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('default ONNX engine runs locally in offscreen worker and switches cleanly with heuristic mode', async () => {
    const fixture = await openFixture('rhythm-toggle', { empty: true });
    try {
      assert.equal(await panel.locator('#revision-level').inputValue(), 'normal');
      await command('setRhythmSettings', {
        settings: { engine: 'onnx', targetWpm: 96, taskMode: 'compose', revisionLevel: 'normal' },
      });
      await startFixture(fixture, { text: 'Hello ONNX!', fixture: false, linear: true, seed: 42, revision: 'onnx-1' });
      const onnxDone = await phase('complete');
      assert.equal(onnxDone.activeRhythmEngine, 'onnx');
      assert.equal(onnxDone.rhythmFallbackReason, null);
      assert(typeof onnxDone.rhythmLatencyMs === 'number' && onnxDone.rhythmLatencyMs > 0);
      assert(onnxDone.diagnostics.some((entry) => entry.event === '节奏模型就绪'));
      assert.equal(await panel.locator('#rhythm-badge').textContent(), 'ONNX 已生效');
      await assertReleased(fixture);

      await command('return');
      await worker.evaluate((id) => chrome.windows.update(id, { focused: true }), originalWindowId);
      await fixture.page.bringToFront();

      await command('setRhythmSettings', {
        settings: { engine: 'heuristic', targetWpm: 80, revisionLevel: 'high' },
      });
      assert.equal(await panel.locator('#revision-level').inputValue(), 'high');
      await startFixture(fixture, {
        text: ' [[draft: rough => Rule]].',
        fixture: false,
        seed: 43,
        revision: 'heur-2',
      });
      const heurDone = await phase('complete');
      assert.equal(heurDone.activeRhythmEngine, 'heuristic');
      assert.equal(heurDone.rhythmFallbackReason, null);
      assert(heurDone.plannedBackspaces >= 5);
      assert.equal(await panel.locator('#rhythm-badge').textContent(), '规则已生效');
      assert.equal(await editor(fixture).inputValue(), 'Hello ONNX! Rule.');
      await assertReleased(fixture);
      await finishFixture(fixture);
    } finally {
      await command('setRhythmSettings', {
        settings: { engine: 'onnx', targetWpm: 72, taskMode: 'compose', revisionLevel: 'normal' },
      });
    }
  });

  await run('existing prompt headings, lists and links outside active block pass readContext and check', async () => withHeuristic(async () => {
    const promptBody = '<h1>Essay Prompt</h1><ol><li>Discuss photosynthesis.</li></ol><p>Reference <a href="https://example.com/bio">study guide</a></p><p><br></p>';
    const fixture = await openFixture('prompt-compat', {
      editable: true,
      customBodyHtml: promptBody,
      caretSelector: '#editor > p:last-child',
    });
    const ctx = await command('readContext', { tabId: fixture.tab.id });
    assert.equal(ctx.phase, 'idle');
    assert.match(ctx.promptSnippet, /Reference study guide/);
    assert.match(ctx.contextBefore, /Reference study guide\n$/);
    await assertReleased(fixture);

    const text = 'Plants capture light energy.';
    await startFixture(fixture, { text, fixture: false, linear: true, revision: 'prompt-compat-1' });
    const done = await phase('complete');
    assert.equal(done.confirmed, text.length);
    assert.match(await editor(fixture).innerText(), /Plants capture light energy\./);
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('cursor inside list item, link or table cell still blocks with targeted guidance', async () => {
    const body = '<h1>Directions</h1><ol><li>List item</li></ol><p>See <a href="https://example.com">ref link</a></p><table><tbody><tr><td>Cell A</td></tr></tbody></table><p><br></p>';
    const fixture = await openFixture('cursor-scope-block', {
      editable: true,
      customBodyHtml: body,
      caretSelector: '#editor ol li',
    });

    const listBlocked = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: { text: 'Answer', fixture: false, linear: true, revision: 'scope-list' },
    });
    assert.equal(listBlocked.phase, 'blocked');
    assert.match(listBlocked.message, /列表/);
    await assertReleased(fixture);

    await editor(fixture).evaluate((el) => {
      const linkNode = el.querySelector('a').firstChild;
      getSelection().collapse(linkNode, 2);
    });
    const linkBlocked = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: { text: 'Answer', fixture: false, linear: true, revision: 'scope-link' },
    });
    assert.equal(linkBlocked.phase, 'blocked');
    assert.match(linkBlocked.message, /链接属性/);
    await assertReleased(fixture);

    await editor(fixture).evaluate((el) => {
      const cellNode = el.querySelector('td').firstChild;
      getSelection().collapse(cellNode, 2);
    });
    const tableBlocked = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: { text: 'Answer', fixture: false, linear: true, revision: 'scope-table' },
    });
    assert.equal(tableBlocked.phase, 'blocked');
    assert.match(tableBlocked.message, /表格/);
    await assertReleased(fixture);
    await fixture.page.close();
  });

  await run('readContext fetches nearby prompt without draft text or preferencesReviewed and releases debugger', async () => {
    const fixture = await openFixture('read-context-only', {
      editable: true,
      customBodyHtml: '<h2>Part B</h2><p>What causes ocean tides?</p><p><br></p>',
      caretSelector: '#editor > p:last-child',
    });
    await command('edit', { draft: { text: '', revision: 'empty-draft', fixture: false } });
    const state = await command('readContext', { tabId: fixture.tab.id });
    assert.equal(state.phase, 'idle');
    assert.equal(state.promptSnippet, 'Part B\nWhat causes ocean tides?');
    assert.match(state.contextBefore, /What causes ocean tides\?\n$/);
    assert.equal(await panel.locator('#draft').inputValue(), '');
    await assertReleased(fixture);
    await fixture.page.close();
  });

  await run('multi-question sequential runs reuse standalone window and return cleanly after last item', async () => withHeuristic(async () => {
    const fixture = await openFixture('multi-question-reuse', {
      editable: true,
      customBodyHtml: '<p>Q1: First prompt</p><p><br></p><p>Q2: Second prompt</p><p><br></p>',
      caretSelector: '#editor > p:nth-child(2)',
    });
    const q1Text = 'Answer one.';
    await startFixture(fixture, { text: q1Text, fixture: false, linear: true, revision: 'q1-seq' });
    const q1Done = await phase('complete');
    assert.equal(q1Done.confirmed, q1Text.length);
    const standalone = await tabByUrl(fixture.url);
    assert.notEqual(standalone.windowId, originalWindowId);
    await assertReleased(fixture);

    await editor(fixture).evaluate((el) => {
      const targetP = el.querySelectorAll('p')[3];
      getSelection().collapse(targetP, 0);
    });
    const q2Text = 'Answer two.';
    await startFixture(fixture, { text: q2Text, fixture: false, linear: true, revision: 'q2-seq' });
    const q2Done = await phase('complete');
    assert.equal(q2Done.confirmed, q2Text.length);
    const afterQ2Tab = await tabByUrl(fixture.url);
    assert.equal(afterQ2Tab.windowId, standalone.windowId);
    const finalBodyText = await editor(fixture).innerText();
    assert.match(finalBodyText, /Answer one\./);
    assert.match(finalBodyText, /Answer two\./);
    await assertReleased(fixture);

    const returned = await command('return');
    assert.equal(returned.canReturn, false);
    const restored = await tabByUrl(fixture.url);
    assert.equal(restored.windowId, originalWindowId);
    await fixture.page.close();
  }));

  await run('blur pause auto-focuses standalone window on resume without manual window focus', async () => {
    const fixture = await openFixture('blur-autofocus');
    await command('setPauseOnBlur', { value: true });
    await startFixture(fixture);
    const standalone = await tabByUrl(fixture.url);
    const otherWindow = await worker.evaluate(() => chrome.windows.create({ url: 'about:blank', focused: true }));
    const paused = await phase('paused', 'reconcile');
    assert.match(paused.message, /失焦/);
    await stableKeys(fixture);
    // Resume directly without manually calling chrome.windows.update(standalone.windowId, { focused: true }).
    await command('resume');
    const done = await phase('complete');
    assert.equal(done.confirmed, PLAN.length);
    assert.equal(await editor(fixture).inputValue(), `${left}${EXPECTED} after`);
    await command('setPauseOnBlur', { value: false });
    await worker.evaluate((id) => chrome.windows.remove(id), otherWindow.id);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('canvas caret blink opacity 0 and 1px shift across pause/resume succeed', async () => {
    const fixture = await openFixture('canvas-blink-shift', {
      iframe: 'canvas', editable: true, empty: true, blinkCaret: true,
    });
    await startFixture(fixture);
    await wait(120);
    await command('pause');
    await phase('paused', 'reconcile');
    // Shift visual caret by +1px while paused and keep blink opacity 0.
    await fixture.page.evaluate(() => {
      const caret = document.getElementById('kix-current-user-cursor-caret');
      const cursor = caret.parentElement;
      const match = /translate\((-?\d+(?:\.\d+)?)px,\s*(-?\d+(?:\.\d+)?)px\)/.exec(cursor.style.transform || '');
      if (match) cursor.style.transform = `translate(${Number(match[1]) + 1}px, ${match[2]}px)`;
      caret.style.opacity = '0';
    });
    await command('resume');
    const final = await phase('complete');
    assert.equal(final.confirmed, PLAN.length);
    assert.equal(await editor(fixture).innerText(), EXPECTED);
    await assertReleased(fixture);
    await finishFixture(fixture);
  });

  await run('local storage persists draft and queue across panel reload while 2-click clearStorage resets all data', async () => {
    await command('clearStorage');
    await panel.reload();
    await panel.waitForSelector('#draft');

    await panel.locator('#mode-queue').click();
    await panel.locator('#draft').fill('First persisted item');
    await panel.locator('#queue-add').click();
    await panel.locator('#draft').fill('Second persisted item');
    await panel.waitForFunction(async () => {
      const stored = await chrome.storage.local.get(['typingPanelDraft', 'typingPanelQueue']);
      return stored.typingPanelDraft?.text === 'Second persisted item' && stored.typingPanelQueue?.items?.length === 2;
    });

    const sessionLeak = await panel.evaluate(() => chrome.storage.session.get(['typingPanelDraft', 'typingPanelQueue']));
    assert.equal(sessionLeak.typingPanelDraft, undefined);
    assert.equal(sessionLeak.typingPanelQueue, undefined);

    await panel.reload();
    await panel.waitForFunction(() => {
      const draftEl = document.getElementById('draft');
      const chips = document.querySelectorAll('#queue-pills .queue-chip');
      return draftEl && draftEl.value === 'Second persisted item' && chips.length === 2;
    });
    assert.equal(await panel.locator('#draft').inputValue(), 'Second persisted item');
    assert.equal(await panel.locator('#queue-pills .queue-chip').count(), 2);

    // Preview toggle button should cleanly expand and collapse #sample
    assert.equal(await panel.locator('#sample').isHidden(), true);
    await panel.locator('#preview-toggle').click();
    assert.equal(await panel.locator('#preview-toggle').getAttribute('aria-expanded'), 'true');
    assert.equal(await panel.locator('#sample').isVisible(), true);
    assert.equal(await panel.locator('#sample').textContent(), 'Second persisted item');
    await panel.locator('#preview-toggle').click();
    assert.equal(await panel.locator('#preview-toggle').getAttribute('aria-expanded'), 'false');
    assert.equal(await panel.locator('#sample').isHidden(), true);

    // 2-click clear confirmation must require second click
    await panel.locator('#clear-draft-btn').click();
    assert.match(await panel.locator('#clear-draft-btn').textContent(), /确认/);
    const stillThere = await panel.evaluate(() => chrome.storage.local.get('typingPanelDraft'));
    assert.equal(stillThere.typingPanelDraft?.text, 'Second persisted item');

    await panel.locator('#clear-draft-btn').click();
    await panel.waitForFunction(async () => {
      const stored = await chrome.storage.local.get(['typingPanelDraft', 'typingPanelQueue', 'typingRunCheckpoint']);
      return !stored.typingPanelDraft && !stored.typingPanelQueue && !stored.typingRunCheckpoint;
    });
    assert.equal(await panel.locator('#draft').inputValue(), '');
    assert.equal(await panel.locator('#mode-single').getAttribute('aria-pressed'), 'true');
  });

  await run('breakpoint detection and one-click applyBreakpoint conserve full draft with smart quotes and markup', async () => withHeuristic(async () => {
    await command('clearStorage');
    const fixture = await openFixture('breakpoint-resume', {
      iframe: 'canvas', editable: true, brailleParagraphs: true, empty: true, smartQuotes: true,
    });
    const rawDraft = 'First sentence with "smart quotes" and spaces. Second [[draft: rough words => clear words]] end.';
    const existingText = 'First sentence with \u201Csmart quotes\u201D and\u00a0';
    const expectedSkipChars = 'First sentence with "smart quotes" and '.length;

    await editor(fixture).evaluate((body, prefill) => {
      const p = document.createElement('p');
      p.style.margin = '0';
      const span = document.createElement('span');
      span.textContent = prefill;
      p.append(span);
      body.replaceChildren(p);
      getSelection().collapse(span.firstChild, prefill.length);
    }, existingText);
    await fixture.page.evaluate(() => {
      const caret = document.getElementById('kix-current-user-cursor-caret');
      caret.parentElement.style.transform = 'translate(297px, 24px)';
    });

    await panel.locator('#draft').fill(rawDraft);
    await panel.waitForFunction(async (expected) => {
      const stored = await chrome.storage.local.get('typingPanelDraft');
      return stored.typingPanelDraft?.text === expected;
    }, rawDraft);

    const fullDraft = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const checkState = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: fullDraft,
    });
    assert.equal(checkState.phase, 'ready');
    assert(checkState.breakpoint, JSON.stringify(checkState));
    assert.equal(checkState.breakpoint.skipChars, expectedSkipChars);

    await panel.locator('#breakpoint-strip').waitFor({ state: 'visible' });
    await panel.locator('#apply-breakpoint').click();
    await panel.waitForFunction(() => {
      const draftEl = document.getElementById('draft');
      const bpEl = document.getElementById('breakpoint-strip');
      return draftEl && draftEl.value === 'spaces. Second [[draft: rough words => clear words]] end.' &&
        bpEl && bpEl.hidden;
    });

    const slicedDraft = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const readyState = await command('state');
    assert.equal(readyState.phase, 'ready');
    assert.equal(readyState.checkedRevision, slicedDraft.revision);

    await command('start', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: slicedDraft,
    });
    const done = await phase('complete');
    assert.equal(done.phase, 'complete');
    const finalBody = (await editor(fixture).innerText())
      .replace(/\u00a0/g, ' ')
      .replace(/[\u201c\u201d]/g, '"');
    assert.equal(finalBody, 'First sentence with "smart quotes" and spaces. Second clear words end.');
    await assertReleased(fixture);
    await command('clearStorage');
    await finishFixture(fixture);
  }));

  assert.deepEqual(failures, []);
} finally {
  try {
    await context?.close();
  } finally {
    await rm(profile, { recursive: true, force: true }).catch(() => undefined);
  }
}

async function run(name, execute) {
  if (filter && !name.toLowerCase().includes(filter)) return;
  const skip = await execute();
  console.log(skip ? `SKIP ${name}. ${skip}` : `PASS ${name}`);
}

async function command(action, args = {}) {
  const input = ['check', 'start'].includes(action) ? { preferencesReviewed: true,
    draft: { text: EXPECTED, fixture: true, revision: 'mvp1-fixture' } } : {};
  return panel.evaluate((message) => chrome.runtime.sendMessage(message), { type: 'panel', action, ...input, ...args });
}

function chromeExtensionPanelUrl() { return `chrome-extension://${new URL(worker.url()).host}/sidepanel.html`; }

async function clickNativePanel(id) {
  await panel.waitForFunction((id) => {
    const sidepanel = chrome.extension.getViews().find((view) => view !== window && view.location.href === location.href);
    const button = sidepanel?.document.getElementById(id);
    return button && !button.disabled ? button : null;
  }, id).then((button) => button.evaluate((element) => element.click()));
}

async function phase(...acceptable) {
  const start = Date.now();
  let current;
  do {
    current = await command('state');
    if (acceptable.includes(current.phase)) return current;
    if (current.phase === 'blocked') break;
    await wait(50);
  } while (Date.now() - start < 45000);
  assert.fail(`Expected ${acceptable.join(' or ')}, got ${JSON.stringify(current)}`);
}

async function browserWindow(id) { return worker.evaluate((windowId) => chrome.windows.get(windowId), id); }

async function tabByUrl(url) {
  const tab = await worker.evaluate(async (wanted) => (await chrome.tabs.query({})).find((candidate) => candidate.url === wanted), url);
  assert(tab, `Fixture tab missing: ${url}`);
  return tab;
}

async function openFixture(name, config = {}) {
  await worker.evaluate((id) => chrome.windows.update(id, { focused: true }), originalWindowId);
  const page = await context.newPage();
  const url = `${origin}${name}/edit?tab=t.0`;
  await page.route(url, (route) => route.fulfill({ contentType: 'text/html', body: fixtureHtml(config) }));
  await page.goto(url);
  await page.bringToFront();
  const tab = await tabByUrl(url);
  assert.equal(tab.windowId, originalWindowId);
  const fixture = { page, tab, url, iframe: Boolean(config.iframe) };
  assert(await editor(fixture).evaluate((body) => body.ownerDocument.activeElement === body));
  return fixture;
}

async function withHeuristic(execute) {
  await command('setRhythmSettings', { settings: { engine: 'heuristic', targetWpm: 72 } });
  try {
    return await execute();
  } finally {
    await command('setRhythmSettings', { settings: { engine: 'onnx', targetWpm: 72, taskMode: 'compose' } });
  }
}

async function startFixture(fixture, draft) {
  const input = { tabId: fixture.tab.id, ...(draft ? { draft } : {}) };
  const checked = await command('check', input);
  assert.equal(checked.phase, 'ready', JSON.stringify(checked));
  await command('start', input);
  await phase('running');
}

async function finishFixture(fixture) {
  await command('return');
  await fixture.page.close();
}

async function assertReleased(fixture) {
  await fixture.page.locator('#docs-typing-mvp-mask').waitFor({ state: 'detached' });
  const attached = await worker.evaluate((tabId) => chrome.debugger.sendCommand({ tabId }, 'Page.getFrameTree')
    .then(() => true, () => false), fixture.tab.id);
  assert.equal(attached, false);
}

function editor(fixture) {
  const root = fixture.iframe ? fixture.page.frameLocator('iframe') : fixture.page;
  return root.locator('#editor');
}

async function countKeys(fixture) { return editor(fixture).evaluate((body) => body.ownerDocument.defaultView.keys.length); }

async function stableKeys(fixture) {
  const before = await countKeys(fixture);
  await wait(380);
  assert.equal(await countKeys(fixture), before);
}

function fixtureHtml(config) {
  const hidden = config.accessibilityMissing ? 'aria-hidden="true"' : '';
  const canvas = config.iframe === 'canvas';
  const bodyText = config.customBodyHtml
    ? config.customBodyHtml
    : config.brailleParagraphs
    ? `<p style="margin:0"><span>${config.initialText ?? initialText}</span></p><p style="margin:0"><span><br></span></p>`
    : config.empty ? '' : initialText;
  const owner = canvas ? ' aria-owns="docs-texteventtarget-descendant"' : '';
  const mirror = canvas ? '<div role="group" id="docs-texteventtarget-descendant"></div>' : '';
  const control = config.editable
    ? `<div id="editor" role="textbox" aria-multiline="true" contenteditable="${canvas || config.customBodyHtml ? 'true' : 'plaintext-only'}"${owner} style="min-height:100px;white-space:${config.collapseWhitespace ? 'normal' : 'pre-wrap'}">${bodyText}</div>`
    : `<textarea id="editor" aria-label="Document content" rows="9" cols="65" ${hidden}>${bodyText}</textarea>`;
  const readyEditor = `${control}${mirror}<script>
      const options = ${JSON.stringify(config)};
      window.keys = [];
      window.keyEvents = [];
      window.bodySamples = [];
      const body = document.querySelector('#editor');
      body.focus();
      if (body.setSelectionRange) body.setSelectionRange(${left.length}, ${left.length});
      else if (options.caretSelector) {
        const targetNode = document.querySelector(options.caretSelector);
        getSelection().collapse(targetNode.firstChild || targetNode, 0);
      }
      else if (options.brailleParagraphs) getSelection().collapse(body.lastElementChild.firstElementChild, 0);
      else getSelection().collapse(body.firstChild || body, ${config.empty ? 0 : left.length});
      body.addEventListener('keyup', (event) => {
        window.keyEvents.push({ type: 'keyup', key: event.key, code: event.code, shiftKey: event.shiftKey, time: performance.now() });
      });
      body.addEventListener('keydown', (event) => {
        window.keyEvents.push({ type: 'keydown', key: event.key, code: event.code, shiftKey: event.shiftKey, time: performance.now() });
        window.keys.push({ key: event.key, time: performance.now() });
        if (event.key === options.suppress) event.preventDefault();
        if (event.key === options.dropOnce && window.keys.filter(({ key }) => key === event.key).length === 1) {
          event.preventDefault();
        }
        if (event.key === options.moveCaretOn) {
          event.preventDefault();
          body.setSelectionRange(0, 0);
        }
        if (event.key === options.changeBodyOn) {
          event.preventDefault();
          const value = body.value;
          const caret = body.selectionStart;
          body.value = value + '!';
          body.setSelectionRange(caret, caret);
          setTimeout(() => {
            body.value = value;
            body.setSelectionRange(caret, caret);
          }, 400);
        }
        if (event.key === options.pauseInputOn) {
          event.preventDefault();
          const caret = body.selectionStart;
          setTimeout(() => body.setRangeText(event.key, caret, caret, 'end'), 1525);
        }
        if (event.key === options.hideAfter) body.setAttribute('aria-hidden', 'true');
      });
      if (options.convertToLink) body.addEventListener('input', () => {
        if (body.textContent !== 'example.com ') return;
        const link = document.createElement('a');
        link.href = 'https://example.com/';
        link.textContent = 'example.com';
        body.replaceChildren(link, document.createTextNode(' '));
        getSelection().collapse(body.lastChild, 1);
      });
      if (options.smartQuotes) body.addEventListener('input', () => {
        const convert = (s) => s
          .replace(/(^|[\\s(])"/g, '$1\\u201C').replace(/"/g, '\\u201D')
          .replace(/(^|[\\s(])'/g, '$1\\u2018').replace(/'/g, '\\u2019');
        const target = body.lastElementChild?.firstElementChild || body.lastElementChild || body;
        const next = convert(target.textContent || '');
        if (next !== target.textContent) {
          target.textContent = next;
          getSelection().collapse(target.firstChild || target, next.length);
        }
      });
      if (options.iframe === 'canvas' && !options.stickyCaret) body.addEventListener('input', () => {
        if (options.brailleWrap && window.keys.length === 1) {
          const mark = options.brailleWrap === true ? ' ' : options.brailleWrap;
          body.firstElementChild.innerHTML = '<span data-ri="0" style="white-space:pre">${left}</span>' +
            '<span data-ri="1" style="white-space:pre"><span contenteditable="false">'+mark+'<br role="presentation"></span></span>' +
            '<span data-ri="2" style="white-space:pre">after</span>';
        }
        if (options.cropAt === window.keys.length) {
          body.firstElementChild.remove();
          if (options.repeatedCrop) {
            const tail = body.lastElementChild;
            tail.textContent = tail.textContent.slice(-17);
            getSelection().collapse(tail.firstChild, tail.textContent.length);
          }
        }
        const lines = body.innerText.split('\\n');
        const caret = parent.document.getElementById('kix-current-user-cursor-caret');
        const pageOffset = options.cropAt && window.keys.length >= options.cropAt ? 200 : 0;
        caret.parentElement.style.transform = 'translate(' + (24 + lines.at(-1).length * 7) + 'px, ' + (pageOffset + 24 + (lines.length - 1) * 18) + 'px)';
        if (options.collapseWhitespace) {
          window.bodySamples.push(Array.from(body.children, (paragraph) => paragraph.textContent).join('\\n'));
        }
      });
    </script>`;
  const iframe = config.iframe
    ? `<iframe class="docs-texteventtarget-iframe" style="width:560px;height:200px;${config.iframe === 'hidden' || canvas ? 'position:absolute;top:-9999px' : ''}"
       srcdoc="${readyEditor.replaceAll('&', '&amp;').replaceAll('"', '&quot;')}"></iframe>` : readyEditor;
  const pages = config.cropAt ? '<div class="kix-rotatingtilemanager-content" style="position:relative;height:400px">' +
    '<div class="kix-page-paginated" style="position:absolute;top:200px;z-index:1;width:640px;height:200px"></div>' +
    '<div class="kix-page-paginated" style="position:absolute;top:0;z-index:0;width:640px;height:200px"></div></div>' :
    '<div class="kix-page-paginated" style="width:640px;height:330px"></div>';
  return `<!doctype html><html><head><meta charset="utf-8"><title>Local Docs editor fixture</title></head>
    <body><button id="outside">Toolbar</button>${canvas ? '<button id="docs-screenreader-menu">Accessibility</button>' : ''}
    <div class="kix-appview-editor" style="position:relative">${canvas ? pages + `<div class="kix-appview-clipped-ui-elements-container" style="position:absolute;inset:0"><div class="kix-cursor" style="display:none;transform:translate(24px,24px)"><div id="kix-current-user-cursor-caret" style="${config.blinkCaret ? 'width:2px;height:18px;opacity:0;' : ''}"></div></div></div>` : ''}${iframe}</div>
    <script>window.outsideClicks = 0; document.querySelector('#outside').onclick = () => { window.outsideClicks++; };</script>
    </body></html>`;
}
