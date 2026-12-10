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
      iframe: 'canvas', editable: true, brailleParagraphs: true, collapseWhitespace: true, empty: true, smartQuotes: true,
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

  await run('Braille cursor boundary 1-2 trailing spaces normalize NBSP <-> space without deadlock under collapseWhitespace', async () => withHeuristic(async () => {
    for (const [name, initial] of [
      ['braille-boundary-1ws', 'questions.\u00a0'],
      ['braille-boundary-2ws', 'questions. \u00a0'],
    ]) {
      const fixture = await openFixture(name, {
        iframe: 'canvas',
        editable: true,
        brailleParagraphs: true,
        collapseWhitespace: true,
        normalizeBoundaryNbsp: true,
        initialText: initial,
        caretAtInitialEnd: true,
      });
      const text = 'We proceed cleanly.';
      await startFixture(fixture, { text, fixture: false, linear: true, revision: name });
      const done = await phase('complete');
      assert.equal(done.confirmed, text.length, JSON.stringify(done));
      const finalLine = (await editor(fixture).evaluate((el) => el.firstElementChild.textContent)).replace(/\u00a0/g, ' ');
      assert.equal(finalLine, initial.replace(/\u00a0/g, ' ') + text);
      await assertReleased(fixture);
      await finishFixture(fixture);
    }
  }));

  await run('pinned footer smart L2 breakpoint one-click startFromBreakpoint, cursorInMiddle warning, and complete badge', async () => withHeuristic(async () => {
    await command('clearStorage');
    const fullEssay = 'Local neural timing keeps inference private inside Chrome.\n' +
      'Each batch verifies against the live accessibility tree safely.';
    const prefillWithTypos = 'Prompt: Explain local inference.\n' +
      'Local nurral timing keeps inference private inside Chrome.\n' +
      'Each batch verifis against the live accessibility';
    const expectedRemaining = ' tree safely.';

    const fixture = await openFixture('smart-breakpoint-ui', {
      iframe: 'canvas',
      editable: true,
      brailleParagraphs: true,
      collapseWhitespace: true,
      empty: true,
    });
    await editor(fixture).evaluate((body, prefill) => {
      const lines = prefill.split('\n');
      const nodes = lines.map((line) => {
        const p = document.createElement('p');
        p.style.margin = '0';
        const span = document.createElement('span');
        span.textContent = line;
        p.append(span);
        return p;
      });
      body.replaceChildren(...nodes);
      const lastSpan = nodes.at(-1).firstElementChild;
      getSelection().collapse(lastSpan.firstChild, lastSpan.textContent.length);
    }, prefillWithTypos);
    await fixture.page.evaluate(() => {
      const caret = document.getElementById('kix-current-user-cursor-caret');
      caret.parentElement.style.transform = 'translate(320px, 42px)';
    });

    // Open native side panel so #start can run real user click flow
    await panel.bringToFront();
    await panel.evaluate((windowId) => {
      const trigger = document.createElement('button');
      trigger.id = 'open-native-panel-bp';
      trigger.onclick = () => { window.openedNativePanelBp = chrome.sidePanel.open({ windowId }); };
      document.body.append(trigger);
    }, fixture.tab.windowId);
    await panel.locator('#open-native-panel-bp').click();
    await panel.evaluate(() => window.openedNativePanelBp);
    await panel.locator('#open-native-panel-bp').evaluate((el) => el.remove());
    await panel.waitForFunction((url) => chrome.runtime.getContexts({ contextTypes: ['SIDE_PANEL'] })
      .then((contexts) => contexts.find((item) => item.documentUrl === url) ?? null), chromeExtensionPanelUrl(), { timeout: 4000 });
    await command('setPreferencesReviewed', { value: true });

    await panel.locator('#draft').fill(fullEssay);
    await panel.waitForFunction(async (expected) => {
      const stored = await chrome.storage.local.get('typingPanelDraft');
      return stored.typingPanelDraft?.text === expected;
    }, fullEssay);
    await fixture.page.bringToFront();

    await clickNativePanel('check');
    const readyState = await phase('ready');
    assert.equal(readyState.breakpoint?.matchMode, 'aligned', JSON.stringify(readyState.breakpoint));
    assert(readyState.breakpoint?.inexactChars > 0);
    assert.equal(readyState.breakpoint?.remainingChars, expectedRemaining.length);

    // Verify #breakpoint-strip is pinned inside .panel-footer and #start shows one-click continuation
    const uiCheck = await panel.evaluate(() => {
      const strip = document.getElementById('breakpoint-strip');
      return {
        inFooter: Boolean(strip?.closest('.panel-footer')),
        visible: !strip?.hidden,
        badge: document.getElementById('breakpoint-badge')?.textContent,
        note: document.getElementById('breakpoint-note')?.textContent,
        startText: document.getElementById('start')?.textContent,
      };
    });
    assert.equal(uiCheck.inFooter, true);
    assert.equal(uiCheck.visible, true);
    assert.equal(uiCheck.badge, '全文对照');
    assert.match(uiCheck.note ?? '', /微调/);
    assert.equal(uiCheck.startText, `从断点续写（余 ${expectedRemaining.length} 字）`);

    // One-click #start in native side panel slices and starts automatically
    await clickNativePanel('start');
    const done = await phase('complete');
    assert.equal(done.confirmed, done.total);
    assert(done.total >= expectedRemaining.length);
    const finalDoc = await editor(fixture).innerText();
    assert(finalDoc.endsWith('accessibility tree safely.'), finalDoc);
    await assertReleased(fixture);

    // Move tab back and test cursorInMiddle + alreadyComplete UI in queue mode
    await command('return');
    await worker.evaluate((id) => chrome.windows.update(id, { focused: true }), originalWindowId);
    await fixture.page.bringToFront();

    // Leave an unwritten sentence after the overlapping text to test the partial-overlap warning.
    await editor(fixture).evaluate((body) => {
      const p = body.lastElementChild;
      const span = p.firstElementChild;
      const full = span.textContent;
      const idx = full.indexOf('tree safely.');
      getSelection().collapse(span.firstChild, idx);
    });
    const longerEssay = fullEssay + ' The final sentence is still unwritten.';
    await panel.locator('#draft').fill(longerEssay);
    await panel.waitForFunction(async (expected) => {
      const stored = await chrome.storage.local.get('typingPanelDraft');
      return stored.typingPanelDraft?.text === expected;
    }, longerEssay);
    const fullDraftObj = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const midCheck = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: fullDraftObj,
    });
    assert.equal(midCheck.breakpoint?.cursorInMiddle, true);
    assert.equal(midCheck.breakpoint?.remainderAlreadyPresent, undefined);
    await panel.waitForFunction(() => document.getElementById('breakpoint-note')?.dataset.tone === 'warn');
    assert.match(await panel.locator('#breakpoint-note').textContent(), /光标疑似在已写文字中间/);
    assert.equal(await panel.locator('#start').textContent(), '请先移光标重检');
    const blockedMidResume = await command('startFromBreakpoint', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draftRevision: midCheck.breakpoint.draftRevision,
      skipChars: midCheck.breakpoint.skipChars,
    });
    assert.equal(blockedMidResume.phase, 'ready');
    assert.match(blockedMidResume.message, /光标疑似在已写文字中间/);

    // Place caret at end with matching complete draft in queue mode -> green complete card + #mark-done-breakpoint
    const shortDone = 'Short completed item.';
    await editor(fixture).evaluate((body, text) => {
      const p = document.createElement('p');
      p.style.margin = '0';
      const span = document.createElement('span');
      span.textContent = text;
      p.append(span);
      body.replaceChildren(p);
      getSelection().collapse(span.firstChild, text.length);
    }, shortDone);
    await panel.locator('#mode-queue').click();
    await panel.locator('#draft').fill(shortDone);
    await panel.locator('#queue-add').click();
    await panel.locator('#draft').fill('Second item.');
    await panel.locator('#queue-pills .queue-pill').first().click();
    await panel.waitForFunction(async (expected) => {
      const stored = await chrome.storage.local.get('typingPanelDraft');
      return stored.typingPanelDraft?.text === expected;
    }, shortDone);
    const q1Draft = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const completeState = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: q1Draft,
    });
    assert.equal(completeState.breakpoint?.alreadyComplete, true);
    await panel.waitForFunction(() => document.getElementById('breakpoint-strip')?.classList.contains('is-complete'));
    assert.equal(await panel.locator('#mark-done-breakpoint').isVisible(), true);
    assert.equal(await panel.locator('#start').textContent(), '仍从头重写');

    await command('clearStorage');
    await fixture.page.close();
  }));

  await run('full remainder after the caret blocks trimming and starting and can be marked done in queue mode', async () => {
    await command('clearStorage');
    const fixture = await openFixture('breakpoint-full-remainder');
    const prefix = 'First sentence is complete. ';
    const fullText = prefix + 'End.';
    await editor(fixture).evaluate((body, { text, caret }) => {
      body.value = text;
      body.setSelectionRange(caret, caret);
    }, { text: fullText, caret: prefix.length });
    await panel.locator('#mode-queue').click();
    await panel.locator('#draft').fill(fullText);
    await panel.waitForFunction(async (text) => {
      const stored = await chrome.storage.local.get(['typingPanelDraft', 'typingPanelQueue']);
      return stored.typingPanelDraft?.text === text && stored.typingPanelQueue?.items?.[0]?.text === text;
    }, fullText);
    const draft = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const input = { tabId: fixture.tab.id, preferencesReviewed: true, draft };
    await command('setPreferencesReviewed', { value: true });
    await fixture.page.bringToFront();
    const checked = await command('check', input);
    assert.equal(checked.phase, 'ready');
    assert.equal(checked.breakpoint?.skipChars, prefix.length);
    assert.equal(checked.breakpoint?.cursorInMiddle, true);
    assert.equal(checked.breakpoint?.remainderAlreadyPresent, true);

    await panel.waitForFunction(() => {
      const start = document.getElementById('start');
      return !start?.disabled && start?.textContent === '仍从头重写';
    });
    assert.match(await panel.locator('#breakpoint-note').textContent(), /光标后已完整包含剩余正文，请移到文末重检或先忽略后再从头重写/);
    assert.equal(await panel.locator('#apply-breakpoint').isHidden(), true);
    assert.equal(await panel.locator('#mark-done-breakpoint').isVisible(), true);
    assert.equal(await panel.locator('#dismiss-breakpoint').textContent(), '忽略');
    assert.equal(await panel.locator('#start').evaluate((button) => button.classList.contains('primary')), false);

    await panel.locator('#start').evaluate((button) => button.click());
    assert.equal(await panel.evaluate(() => document.activeElement?.id), 'dismiss-breakpoint');
    assert.equal((await command('state')).phase, 'ready');

    const trim = await command('applyBreakpoint', { tabId: fixture.tab.id });
    const resume = await command('startFromBreakpoint', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draftRevision: checked.breakpoint.draftRevision,
      skipChars: checked.breakpoint.skipChars,
    });
    for (const rejected of [trim, resume]) {
      assert.equal(rejected.phase, 'ready');
      assert.match(rejected.message, /光标后已完整包含剩余正文/);
    }
    await stableKeys(fixture);
    assert.equal(await countKeys(fixture), 0);
    assert.equal(await editor(fixture).inputValue(), fullText);
    assert.equal(await panel.locator('#draft').inputValue(), fullText);

    await panel.locator('#dismiss-breakpoint').click();
    await panel.waitForFunction(() => document.getElementById('start')?.textContent === '开始写入');
    assert.equal((await command('state')).breakpoint, null);

    await fixture.page.bringToFront();
    assert.equal((await command('check', input)).breakpoint?.remainderAlreadyPresent, true);
    await panel.locator('#mark-done-breakpoint').click();
    await phase('idle');
    await panel.waitForFunction(async () => {
      const stored = await chrome.storage.local.get('typingPanelQueue');
      return stored.typingPanelQueue?.items?.[0]?.status === 'done';
    });
    await assertReleased(fixture);
    await command('clearStorage');
    await fixture.page.close();
  });

  await run('action badge reflects reconcile/blocked state and text mismatch keeps accessibilityHelp=false with mismatch diagnostics', async () => withHeuristic(async () => {
    const fixture = await openFixture('mismatch-badge', { suppress: 'X' });
    await startFixture(fixture, { text: 'AXZ', fixture: false, linear: true, revision: 'mismatch-badge' });
    const reconcileState = await phase('reconcile');
    assert.equal(reconcileState.accessibilityHelp, false);
    assert.equal(await panel.locator('#accessibility-help').isHidden(), true);
    assert(reconcileState.diagnostics.some((entry) => entry.event === '核对失配详情' && /editorNodeMatch=true/.test(entry.detail ?? '')));
    assert.match(reconcileState.message, /检查光标位置/);
    assert.equal(await worker.evaluate(() => chrome.action.getBadgeText({})), '!');

    await command('stop');
    await phase('stopped');
    assert.equal(await worker.evaluate(() => chrome.action.getBadgeText({})), '');
    await assertReleased(fixture);
    await finishFixture(fixture);
  }));

  await run('one-click startFromBreakpoint rollback preserves original draft, queue item, and checkpoint when caret moves before start', async () => withHeuristic(async () => {
    await command('clearStorage');
    const q1Full = 'First sentence already written. Remaining text to type cleanly.';
    const writtenPrefix = 'First sentence already written. ';
    const editorPrefill = 'First sentence already written.\u00a0';
    const fixture = await openFixture('bp-rollback-tx', {
      iframe: 'canvas',
      editable: true,
      brailleParagraphs: true,
      collapseWhitespace: true,
      empty: true,
    });
    await editor(fixture).evaluate((body, prefill) => {
      const p = document.createElement('p');
      p.style.margin = '0';
      const span = document.createElement('span');
      span.textContent = prefill;
      p.append(span);
      body.replaceChildren(p);
      getSelection().collapse(span.firstChild, prefill.length);
    }, editorPrefill);
    await fixture.page.evaluate(() => {
      const caret = document.getElementById('kix-current-user-cursor-caret');
      caret.parentElement.style.transform = 'translate(248px, 24px)';
    });

    await panel.locator('#mode-queue').click();
    await panel.locator('#draft').fill(q1Full);
    await panel.locator('#queue-add').click();
    await panel.locator('#draft').fill('Q2 text');
    await panel.locator('#queue-pills .queue-pill').first().click();
    await panel.waitForFunction(async (expected) => {
      const stored = await chrome.storage.local.get(['typingPanelDraft', 'typingPanelQueue']);
      return stored.typingPanelDraft?.text === expected &&
        stored.typingPanelQueue?.items?.[0]?.text === expected;
    }, q1Full);

    // Seed a checkpoint matching Q1 on this document
    await panel.evaluate(async ({ fileId, finalText, confirmedText }) => {
      const stored = await chrome.storage.local.get('typingPanelDraft');
      await chrome.storage.local.set({
        typingRunCheckpoint: {
          fileId,
          documentTab: 't.0',
          draftRevision: stored.typingPanelDraft.revision,
          finalText,
          confirmedText,
          confirmedSteps: confirmedText.length,
          totalSteps: finalText.length,
          updatedAt: new Date().toISOString(),
        },
      });
    }, { fileId: 'bp-rollback-tx', finalText: q1Full, confirmedText: writtenPrefix });

    // Force background ready() storage state reload or check with draft directly
    const fullDraftObj = await panel.evaluate(async () => (await chrome.storage.local.get('typingPanelDraft')).typingPanelDraft);
    const readyState = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: fullDraftObj,
    });
    assert.equal(readyState.phase, 'ready');
    assert.equal(readyState.breakpoint?.skipChars, writtenPrefix.length);
    const resumeRequest = {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draftRevision: readyState.breakpoint.draftRevision,
      skipChars: readyState.breakpoint.skipChars,
    };
    const storageKeys = ['typingPanelDraft', 'typingPanelQueue', 'typingRunCheckpoint'];
    const beforeStaleRequests = await panel.evaluate((keys) => chrome.storage.local.get(keys), storageKeys);
    for (const staleFields of [{ draftRevision: 'stale-revision' }, { skipChars: resumeRequest.skipChars - 1 }]) {
      const rejected = await command('startFromBreakpoint', { ...resumeRequest, ...staleFields });
      assert.equal(rejected.phase, 'ready');
      assert.match(rejected.message, /断点已更改/);
      assert.deepEqual(rejected.breakpoint, readyState.breakpoint);
    }
    assert.equal(await countKeys(fixture), 0);
    assert.deepEqual(await panel.evaluate((keys) => chrome.storage.local.get(keys), storageKeys), beforeStaleRequests);

    // Move caret in Docs BEFORE startFromBreakpoint fires -> runner rejects startup at !opened
    await editor(fixture).evaluate((body) => {
      const span = body.firstElementChild.firstElementChild;
      getSelection().collapse(span.firstChild, 0);
    });
    await command('startFromBreakpoint', resumeRequest);
    const blockedState = await phase('blocked');
    assert.match(blockedState.message, /正文|光标/);
    assert.equal((await tabByUrl(fixture.url)).windowId, originalWindowId);
    assert.equal(await countKeys(fixture), 0);

    // Verify original draft, queue item, and checkpoint were NOT truncated or deleted
    const preserved = await panel.evaluate((keys) => chrome.storage.local.get(keys), storageKeys);
    assert.equal(preserved.typingPanelDraft?.text, q1Full);
    assert.equal(preserved.typingPanelQueue?.items?.[0]?.text, q1Full);
    assert.equal(preserved.typingRunCheckpoint?.confirmedText, writtenPrefix);

    // Restore caret and focus fixture tab, re-check, and run startFromBreakpoint cleanly to completion
    await worker.evaluate((id) => chrome.windows.update(id, { focused: true }), originalWindowId);
    await fixture.page.bringToFront();
    await editor(fixture).evaluate((body, prefillLen) => {
      const span = body.firstElementChild.firstElementChild;
      getSelection().collapse(span.firstChild, prefillLen);
    }, writtenPrefix.length);
    const rechecked = await command('check', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draft: preserved.typingPanelDraft,
    });
    assert.equal(rechecked.phase, 'ready');
    assert.equal(rechecked.breakpoint?.skipChars, writtenPrefix.length);
    await command('startFromBreakpoint', {
      ...resumeRequest,
      draftRevision: rechecked.breakpoint.draftRevision,
      skipChars: rechecked.breakpoint.skipChars,
    });
    const done = await phase('complete');
    assert.equal(done.confirmed, done.total);
    assert(done.total >= q1Full.length - writtenPrefix.length);
    const finalBody = (await editor(fixture).innerText()).replace(/\u00a0/g, ' ');
    assert.equal(finalBody, q1Full);

    // After successful open + completion, draft and queue item were committed to remaining text and old checkpoint cleared
    const committed = await panel.evaluate((keys) => chrome.storage.local.get(keys), storageKeys);
    assert.equal(committed.typingPanelDraft?.text, 'Remaining text to type cleanly.');
    assert.equal(committed.typingPanelQueue?.items?.[0]?.text, 'Remaining text to type cleanly.');
    assert.equal(committed.typingRunCheckpoint, undefined);

    await assertReleased(fixture);
    await command('clearStorage');
    await finishFixture(fixture);
  }));

  await run('startFromBreakpoint rolls back if the active queue item changes during startup', async () => withHeuristic(async () => {
    const { fixture, draft, queue, prefix, breakpoint } = await openQueuedBreakpoint('bp-queue-switch');
    const checkpoint = {
      fileId: 'bp-queue-switch', documentTab: 't.0', draftRevision: draft.revision,
      finalText: draft.text, confirmedText: prefix, confirmedSteps: prefix.length, totalSteps: draft.text.length,
      updatedAt: new Date().toISOString(),
    };
    await panel.evaluate((checkpoint) => chrome.storage.local.set({ typingRunCheckpoint: checkpoint }), checkpoint);

    const secondId = queue.items[1].id;
    await worker.evaluate(({ tabId, secondId }) => {
      const sendCommand = chrome.debugger.sendCommand.bind(chrome.debugger);
      chrome.debugger.sendCommand = async (target, method, params) => {
        if (target.tabId === tabId && method === 'Runtime.callFunctionOn') {
          chrome.debugger.sendCommand = sendCommand;
          // Switch the queue after launch, during the runner's startup read.
          const { typingPanelQueue } = await chrome.storage.local.get('typingPanelQueue');
          await chrome.storage.local.set({ typingPanelQueue: { ...typingPanelQueue, activeId: secondId } });
        }
        return sendCommand(target, method, params);
      };
    }, { tabId: fixture.tab.id, secondId });

    const starting = await command('startFromBreakpoint', {
      tabId: fixture.tab.id,
      preferencesReviewed: true,
      draftRevision: breakpoint.draftRevision,
      skipChars: breakpoint.skipChars,
    });
    assert.equal(starting.phase, 'starting');
    const blocked = await phase('blocked');
    assert.match(blocked.message, /无法保存裁剪后的草稿/);
    assert.equal((await tabByUrl(fixture.url)).windowId, fixture.tab.windowId);
    assert.equal(await countKeys(fixture), 0);
    assert.equal(await editor(fixture).inputValue(), prefix);
    await assertReleased(fixture);
    assert.deepEqual(await panel.evaluate(() => chrome.storage.local.get([
      'typingPanelDraft', 'typingPanelQueue', 'typingRunCheckpoint',
    ])), {
      typingPanelDraft: draft,
      typingPanelQueue: { ...queue, activeId: secondId },
      typingRunCheckpoint: checkpoint,
    });
    await command('clearStorage');
    await fixture.page.close();
  }));

  await run('standalone breakpoint trim locks the panel and processes an edit queued during its save', async () => {
    const { fixture, remainder } = await openQueuedBreakpoint('bp-save-lock');
    const edited = { text: 'Edit received while saving.', fixture: false, revision: 'bp-save-lock-edit' };
    await worker.evaluate(({ remainder, revision }) => {
      const set = chrome.storage.local.set.bind(chrome.storage.local);
      const saving = Promise.withResolvers();
      const release = Promise.withResolvers();
      const edit = Promise.withResolvers();
      const observeEdit = (request) => {
        if (request.action === 'edit' && request.draft?.revision === revision) edit.resolve();
      };
      chrome.runtime.onMessage.addListener(observeEdit);
      chrome.storage.local.set = (values) => {
        if (values.typingPanelDraft?.text !== remainder) return set(values);
        saving.resolve();
        return release.promise.then(() => set(values));
      };
      globalThis.trimTest = {
        saving: saving.promise,
        edit: edit.promise,
        release() {
          chrome.storage.local.set = set;
          chrome.runtime.onMessage.removeListener(observeEdit);
          release.resolve();
        },
      };
    }, { remainder, revision: edited.revision });
    const waitForTrimEvent = (event) => worker.evaluate((event) => Promise.race([
      globalThis.trimTest[event],
      new Promise((_, reject) => setTimeout(() => reject(new Error(`Timed out waiting for trim test event ${event}`)), 4000)),
    ]), event);

    try {
      await panel.locator('#apply-breakpoint').click();
      await waitForTrimEvent('saving');
      assert.equal(await panel.locator('#draft').evaluate((input) => input.readOnly), true);
      for (const selector of ['#apply-breakpoint', '#dismiss-breakpoint', '#mark-done-breakpoint', '#queue-add', '#start']) {
        assert(await panel.locator(selector).isDisabled(), selector);
      }
      assert.equal(await panel.locator('#queue-pills .queue-pill:disabled').count(), 2);
      await panel.evaluate((draft) => {
        window.editAfterTrim = chrome.runtime.sendMessage({ type: 'panel', action: 'edit', draft });
      }, edited);
      await waitForTrimEvent('edit');
    } finally {
      await worker.evaluate(() => {
        globalThis.trimTest.release();
        delete globalThis.trimTest;
      });
    }

    assert.equal((await panel.evaluate(() => window.editAfterTrim)).phase, 'idle');
    await panel.waitForFunction(async ({ text, revision }) => {
      const { typingPanelDraft } = await chrome.storage.local.get('typingPanelDraft');
      const editor = document.getElementById('draft');
      return typingPanelDraft?.revision === revision && editor.value === text && !editor.readOnly;
    }, edited);
    assert.equal(await panel.locator('#queue-pills .queue-pill:enabled').count(), 2);
    await command('clearStorage');
    await fixture.page.close();
  });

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

async function openQueuedBreakpoint(name) {
  await command('clearStorage');
  const fixture = await openFixture(name);
  const prefix = 'First sentence is complete. ';
  const remainder = 'Finish writing the first answer.';
  const draft = { text: prefix + remainder, revision: name, fixture: false, linear: true };
  const queue = {
    mode: 'queue',
    activeId: 'q1',
    items: [
      { id: 'q1', label: 'Q1', prompt: prefix.trim(), text: draft.text, status: 'pending' },
      { id: 'q2', label: 'Q2', prompt: '', text: 'Keep the second answer as written.', status: 'pending' },
    ],
  };
  await editor(fixture).evaluate((body, prefix) => {
    body.value = prefix;
    body.setSelectionRange(prefix.length, prefix.length);
  }, prefix);
  await panel.evaluate(({ draft, queue }) => chrome.storage.local.set({
    typingPanelDraft: draft, typingPanelQueue: queue,
  }), { draft, queue });
  const checked = await command('check', { tabId: fixture.tab.id, draft });
  assert.equal(checked.phase, 'ready', JSON.stringify(checked));
  assert.equal(checked.breakpoint?.skipChars, prefix.length);
  return { fixture, draft, queue, prefix, remainder, breakpoint: checked.breakpoint };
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
    ? (config.caretAtInitialEnd
      ? `<p style="margin:0"><span>${config.initialText ?? initialText}</span></p>`
      : `<p style="margin:0"><span>${config.initialText ?? initialText}</span></p><p style="margin:0"><span><br></span></p>`)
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
      else if (options.caretAtInitialEnd) {
        const span = body.firstElementChild?.firstElementChild || body.firstElementChild || body;
        getSelection().collapse(span.firstChild || span, (span.textContent || '').length);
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
        if (options.normalizeBoundaryNbsp) {
          const span = body.firstElementChild?.firstElementChild;
          if (span) {
            const raw = span.textContent || '';
            const next = raw
              .replace(/^(questions\\.)\\u00a0([A-Za-z])/, '$1 $2')
              .replace(/^(questions\\.) \\u00a0([A-Za-z])/, '$1\\u00a0 $2');
            if (next !== raw) {
              span.textContent = next;
              getSelection().collapse(span.firstChild || span, next.length);
            }
          }
        }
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
