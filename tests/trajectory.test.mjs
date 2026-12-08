import assert from 'node:assert/strict';
import test from 'node:test';
import { docsLocation } from '../src/shared.ts';
import {
  anchorAt, batchLowWatermark, compilePlan, compileText, describeDifference, detectDraftBreakpoint, EXPECTED,
  extractBatchActualSlice, inspectDraftMarkup, inspectText, isSmartQuoteMatch, keyParameters, matchesBody, matchWindow,
  parseCanvasPosition, PLAN, planBatchRecovery, PRINTABLE_ASCII, REVISION_PRESETS, sameCanvasPosition, sameTextPosition,
  sliceDraftAfterFinalChars, splitBatches, verifyFinalConservation,
} from '../src/trajectory.ts';

test('the fixed plan corrects Tesr, inserts Enter and retypes the full prefix one key at a time', () => {
  assert.equal(PLAN.length, 39);
  assert.equal(PLAN[3].after, 'Tesr');
  assert.equal(PLAN[4].kind, 'backspace');
  assert.equal(PLAN[6].after, 'Test\n');
  assert.equal(PLAN[13].after, 'Test\nThe pla');
  assert(PLAN[14].ikiMs > 1000);
  assert(PLAN[14].dwellMs >= 1);
  assert(PLAN.slice(14, 21).every((step) => step.kind === 'backspace'));
  assert.equal(PLAN[20].after, 'Test\n');
  assert.equal(PLAN.at(-1).after, EXPECTED);
  assert.equal(keyParameters(PLAN[0]).modifiers, 8);
  assert.equal(keyParameters(PLAN[4]).text, undefined);
});

test('replay rejects erasing text outside the insertion, joining paragraphs, and changing the target', () => {
  const backspace = { kind: 'backspace', ikiMs: 140, dwellMs: 50 };
  assert.throws(() => compilePlan([backspace], ''), /boundary/);
  assert.throws(() => compilePlan([{ kind: 'enter', ikiMs: 100, dwellMs: 50 }, backspace], ''), /boundary/);
  assert.throws(() => compilePlan([{ kind: 'character', character: 'Q', ikiMs: 150, dwellMs: 50 }], 'X'), /final text/);
});

test('the text compiler covers every printable ASCII key and preserves paragraph and space counts', () => {
  const text = PRINTABLE_ASCII + '\r\n\r\n  End  ';
  const plan = compileText(text, { linear: true });
  assert.equal(new Set(PRINTABLE_ASCII).size, 95);
  assert.equal(plan.text, PRINTABLE_ASCII + '\n\n  End  ');
  assert.equal(plan.steps.length, 104);
  assert.equal(plan.steps.filter((step) => step.kind === 'enter').length, 2);
  assert.equal(plan.steps.at(-1).after, plan.text);
  for (const step of plan.steps.slice(0, 95)) assert.equal(keyParameters(step).text, step.character);
  const mapping = Object.fromEntries(plan.steps.slice(0, 95).map((step) => [step.character, keyParameters(step)]));
  assert.deepEqual(mapping['@'], { key: '@', text: '@', code: 'Digit2', nativeCode: 50, modifiers: 8, unmodifiedText: '2' });
  assert.deepEqual(mapping['"'], { key: '"', text: '"', code: 'Quote', nativeCode: 222, modifiers: 8, unmodifiedText: "'" });
  assert.deepEqual(mapping['\\'], { key: '\\', text: '\\', code: 'Backslash', nativeCode: 220, modifiers: 0, unmodifiedText: '\\' });
  assert.equal(compileText(EXPECTED, true).steps.length, 39);
  assert.equal(compileText(EXPECTED, { linear: true }).steps.length, EXPECTED.length);
});

test('invalid characters are located by paragraph and code point before compiling any keys', () => {
  const analysis = inspectText('ABC\r\n🙂x\t\n');
  assert.equal(analysis.count, 8);
  assert.equal(analysis.paragraphs, 3);
  assert.match(analysis.issue, /第 2 段第 1 个字符 U\+1F642.*第 2 段第 3 个字符 U\+0009/);
  assert.throws(() => compileText(analysis.text), /U\+1F642/);
  assert.throws(() => compileText(''), /请先输入/);
});

test('a readback must match the editor, caret, entire inserted text and adjacent original text', () => {
  const original = { text: 'Left | Right', caret: 6, editorNode: 14 };
  const anchor = anchorAt(original);
  const after = { text: `Left |${EXPECTED} Right`, caret: 6 + EXPECTED.length, editorNode: 14 };
  assert(matchesBody(after, anchor, EXPECTED));
  assert(!matchesBody({ ...after, caret: after.caret - 1 }, anchor, EXPECTED));
  assert(!matchesBody({ ...after, editorNode: 30 }, anchor, EXPECTED));
  assert(!matchesBody({ ...after, text: after.text.slice(0, -1) }, anchor, EXPECTED));
  assert(!matchesBody(original, anchor, EXPECTED));
  assert.throws(() => anchorAt({ text: 'A🙂B', caret: 2, editorNode: 14 }), /splits/);
});

test('documented Braille boundary spaces never normalize spaces in the original body or a single interior space', () => {
  const original = { text: 'A\u00a0B\nRight ', caret: 3, editorNode: 14, brailleParagraphs: true };
  const anchor = anchorAt(original);
  const after = { ...original, text: 'A\u00a0BThe\u00a0\nRight ', caret: 7 };
  assert(matchesBody(after, anchor, 'The '));
  assert(!matchesBody({ ...after, brailleParagraphs: false }, anchor, 'The '));
  assert(!matchesBody({ ...after, text: 'A BThe\u00a0\nRight ' }, anchor, 'The '));
  assert(!matchesBody({ ...after, text: 'A\u00a0BThe\u00a0\nRight\u00a0' }, anchor, 'The '));
  assert(!matchesBody({ ...after, text: 'A\u00a0BThe\u00a0p\nRight ', caret: 8 }, anchor, 'The p'));
  assert(!matchesBody({ ...after, text: 'A\u00a0BThe\u00a0Right ' }, { ...anchor, right: 'Right ' }, 'The '));
  const whitespace = { text: '\u00a0!\nKeep\u00a0 two\u00a0 ', caret: 14, editorNode: 3, brailleParagraphs: true };
  assert(matchesBody(whitespace, anchorAt({ ...whitespace, text: '', caret: 0 }), ' !\nKeep  two  '));
});

test('cropped Braille reads require same editor, current edit and a unique overlap with the previous read', () => {
  const known = 'Known rows before this crossing. Now a different line.';
  const anchor = anchorAt({ text: '', caret: 0, editorNode: 12 });
  const last = { start: 0, end: known.length };
  const text = known + 'A';
  const crop = { text: text.slice(8), caret: text.length - 8, editorNode: 12, canvasPosition: '1:100:96', brailleParagraphs: true };
  assert.deepEqual(matchWindow(crop, anchor, text, last, known), { start: 8, end: text.length });
  assert.equal(matchWindow({ ...crop, editorNode: 31 }, anchor, text, last, known), undefined);
  assert.equal(matchWindow({ ...crop, caret: crop.caret - 1 }, anchor, text, last, known), undefined);
  assert.equal(matchWindow({ ...crop, text: 'A', caret: 1 }, anchor, text, last, known), undefined);
  assert.equal(matchWindow(crop, anchor, text, { start: 0, end: 10 }, known), undefined);
  const repeated = '0123456789abcdef'.repeat(3);
  const repeatedCrop = { ...crop, text: repeated.slice(-16) + 'A', caret: 17 };
  assert.equal(matchWindow(repeatedCrop, anchor, repeated + 'A', { start: 0, end: repeated.length }, repeated), undefined);
});

test('only actual Docs editor URLs are accepted and the inner document tab is retained', () => {
  assert.deepEqual(docsLocation('https://docs.google.com/document/u/2/d/abc-/edit?tab=t.extra'),
    { fileId: 'abc-', documentTab: 't.extra' });
  assert.equal(docsLocation('https://docs.google.com/document/d/abc/edit').documentTab, 't.0');
  assert.equal(docsLocation('https://docs.google.com/document/d/abc/preview'), null);
  assert.equal(docsLocation('https://docs.google.com/document/d/abc/edit?mode=suggesting'), null);
  assert.equal(docsLocation('https://docs.google.com.example.org/document/d/abc/edit'), null);
});

test('inspectText normalizes common typographic English punctuation while rejecting unsupported symbols', () => {
  const analysis = inspectText('\u201CHello,\u201D she said\u2014\u2018ok\u2019 \u2013 wait\u2026\u00A0end');
  assert.equal(analysis.issue, '');
  assert.equal(analysis.text, '"Hello," she said--\'ok\' - wait... end');
});

test('Braille smart-quote equivalence matches curly quotes only inside inserted text when brailleParagraphs is true', () => {
  assert.equal(isSmartQuoteMatch('\u201c', '"'), true);
  assert.equal(isSmartQuoteMatch('\u201d', '"'), true);
  assert.equal(isSmartQuoteMatch('\u2018', "'"), true);
  assert.equal(isSmartQuoteMatch('\u2019', "'"), true);
  assert.equal(isSmartQuoteMatch('\u2018', '"'), false);

  const original = { text: '"Left" | \'Right\'', caret: 8, editorNode: 14, brailleParagraphs: true };
  const anchor = anchorAt(original);
  const inserted = '"Hi" \'ok\'';
  const after = {
    ...original,
    text: `"Left" |\u201CHi\u201D \u2018ok\u2019 'Right'`,
    caret: 8 + inserted.length,
  };
  assert.equal(matchesBody(after, anchor, inserted), true);
  assert.equal(describeDifference(after, anchor, inserted), undefined);
  assert.equal(matchesBody({ ...after, brailleParagraphs: false }, anchor, inserted), false);
  // Original left/right quotes must remain exact ASCII.
  assert.equal(matchesBody({ ...after, text: `\u201CLeft\u201D |\u201CHi\u201D \u2018ok\u2019 'Right'` }, anchor, inserted), false);
  assert.equal(matchesBody({ ...after, text: `"Left" |\u201CHi\u201D \u2018ok\u2019 \u2018Right\u2019` }, anchor, inserted), false);
});

test('matchWindow uses lowWatermark across backspaced rewrites and sameTextPosition detects net-zero caret moves', () => {
  const anchor = anchorAt({ text: '', caret: 0, editorNode: 12 });
  const prefix = 'Alpha bravo charlie delta echo '; // 31 chars
  const prior = prefix + 'tesr'; // 35 chars
  const inserted = prefix + 'test'; // 35 chars
  const lowWatermark = prefix.length + 3; // 34 (backspace erased index 34)
  const crop = {
    text: inserted.slice(18),
    caret: inserted.length - 18,
    editorNode: 12,
    canvasPosition: '1:100:96',
    brailleParagraphs: true,
  };
  // Untouched overlap [18, 34) is exactly 16 chars -> valid.
  assert.deepEqual(matchWindow(crop, anchor, inserted, { start: 18, end: 35 }, prior, lowWatermark), {
    start: 18,
    end: 35,
  });
  // Shift crop start to 19 -> untouched overlap [19, 34) is only 15 chars, even though [19, 35) would be 16 -> must reject!
  const shortUntouchedCrop = {
    ...crop,
    text: inserted.slice(19),
    caret: inserted.length - 19,
  };
  assert.equal(matchWindow(shortUntouchedCrop, anchor, inserted, { start: 19, end: 35 }, prior, lowWatermark), undefined);
  // Even when prior === inserted (net-zero rewrite), lowWatermark still blocks overlap across rewritten region.
  assert.equal(matchWindow(shortUntouchedCrop, anchor, inserted, { start: 19, end: 35 }, inserted, lowWatermark), undefined);

  assert.equal(sameTextPosition('Tesr', 'Test'), true);
  assert.equal(sameTextPosition('First\nSec', 'First\nOne'), true);
  assert.equal(sameTextPosition('First', 'First\n'), false);
  assert.equal(sameTextPosition('abc', 'abcd'), false);

  const steps = compilePlan([
    { kind: 'character', character: 'a', ikiMs: 10, dwellMs: 10 },
    { kind: 'character', character: 'b', ikiMs: 10, dwellMs: 10 },
    { kind: 'backspace', ikiMs: 10, dwellMs: 10 },
    { kind: 'character', character: 'c', ikiMs: 10, dwellMs: 10 },
  ], 'ac');
  assert.equal(batchLowWatermark(anchor, '', steps), 0);
  assert.equal(batchLowWatermark(anchorAt({ text: 'XY', caret: 2, editorNode: 1 }), 'ab', steps.slice(2)), 3);
});

test('compileText injects deterministic seeded typos obeying all safety red lines and conserving final text', () => {
  const sample = [
    'First paragraph starts with ordinary prose about documenting engineering work accurately.',
    'Second paragraph checks that quoted "example" and \'apostrophe\' and hyphen-ated and (parenthesized) stay clean.',
    'Third paragraph avoids https://example.com/resource and domain.com plus 1. numbered items.',
    'Fourth paragraph repeats realistic writing sentences so statistical typo triggers stay well calibrated across words.',
  ].join('\n');

  const planA = compileText(sample, { seed: 42 });
  const planB = compileText(sample, { seed: 42 });
  assert.deepEqual(planA, planB);
  assert.equal(planA.text, sample);
  assert.equal(planA.steps.at(-1).after, sample);
  verifyFinalConservation(planA, { left: 'LEFT|', right: '|RIGHT' });

  const backspaces = planA.steps.filter((s) => s.kind === 'backspace');
  assert(backspaces.length >= 1, 'Expected at least one simulated typo correction in ~390-char sample');

  for (let seed = 1; seed <= 10; seed++) {
    const plan = compileText(sample, { seed });
    assert.equal(plan.steps.at(-1).after, sample);
    for (const step of plan.steps) {
      if (step.kind === 'backspace') {
        assert(!step.before.endsWith('\n') && step.before.length > 0);
      }
    }
  }

  // Exclusion zone stress test with typoRate = 1.0:
  const excluded = [
    'abc "quotedword" \'singleword\' hyphen-word (parenword) dotted.word https://example.com/path',
    'abcdefg', // cols 0..2 protected; only index >= 3 can typo!
  ].join('\n');
  const stressPlan = compileText(excluded, { seed: 99, typoRate: 1.0 });
  assert.equal(stressPlan.steps.at(-1).after, excluded);
  // Line 1 has NO eligible token starting at col >= 3 except none (all tokens on line 1 either len<4 or have forbidden chars),
  // and on line 2 'abcdefg', cols 0..2 ('abc') must never be backspaced.
  for (const step of stressPlan.steps) {
    if (step.kind === 'backspace') {
      const lastLine = step.before.split('\n').at(-1);
      assert(lastLine.length > 3, `Backspace touched protected line-start col <= 3: ${JSON.stringify(lastLine)}`);
    }
  }
  const typoTokens = stressPlan.steps.filter((s) => s.source === 'typo');
  assert(typoTokens.every((s) => /[a-zA-Z]/.test(s.character)));
});

test('compileText optionally parses inline [[draft: ... => ...]] markup with cognitive pause', () => {
  const input = 'This [[draft: shows that => demonstrates]] the architecture.';
  const literalPlan = compileText(input, { linear: true });
  assert.equal(literalPlan.text, input);

  const draftPlan = compileText(input, { draftMarkup: true, seed: 7, typoRate: 0 });
  assert.equal(draftPlan.text, 'This demonstrates the architecture.');
  assert.equal(draftPlan.steps.at(-1).after, 'This demonstrates the architecture.');
  const cognitiveSteps = draftPlan.steps.filter((s) => s.pauseHint === 'cognitive');
  assert.equal(cognitiveSteps.length, 1);
  assert.equal(cognitiveSteps[0].kind, 'backspace');
  assert.equal(draftPlan.steps.filter((s) => s.source === 'draft-backspace').length, 'shows that'.length);
  assert.equal(draftPlan.steps.filter((s) => s.source === 'draft-revision').length, 'demonstrates'.length);

  assert.throws(() => compileText('[[draft: line1\nline2 => fixed]]', { draftMarkup: true }), /换行/);
  assert.throws(() => compileText('[[draft:  => fixed]]', { draftMarkup: true }), /不能为空/);
});

test('splitBatches respects word boundaries, backspace isolation, long pauses and 8-step cap', () => {
  const plan = compileText('abcdefghij kl. m\nn', { linear: true });
  const timings = plan.steps.map((s) => ({ ikiMs: s.ikiMs, dwellMs: s.dwellMs }));
  // Force a >= 350ms pause before 'l' in 'kl.'
  const idxL = plan.steps.findIndex((s) => s.kind === 'character' && s.character === 'l');
  timings[idxL] = { ikiMs: 360, dwellMs: 55 };

  const batches = splitBatches(plan.steps, timings, 8);
  assert.deepEqual(
    batches.map((b) => b.steps.map((s) => (s.kind === 'enter' ? '\n' : s.character)).join('')),
    ['abcdefgh', 'ij ', 'k', 'l.', ' ', 'm\n', 'n'],
  );
  assert(batches.every((b) => b.steps.length <= 8));

  // PLAN isolates Backspace sequences cleanly and splits before Enter (>= 350ms pause)
  const planBatches = splitBatches(PLAN, PLAN.map((s) => ({ ikiMs: s.ikiMs, dwellMs: s.dwellMs })), 8);
  assert.equal(planBatches[0].after, 'Tesr');
  assert.equal(planBatches[1].steps.length, 1);
  assert.equal(planBatches[1].steps[0].kind, 'backspace');
  assert.equal(planBatches[2].after, 'Test');
  assert.equal(planBatches[3].after, 'Test\n');
});

test('extractBatchActualSlice and planBatchRecovery handle tail drops, mid-batch drops, cropped Braille windows and safety limits', () => {
  const anchor = anchorAt({ text: '', caret: 0, editorNode: 10 });
  const uncroppedPrev = { start: 0, end: 0 };

  // Mid-batch drop: 'abc' -> 'ac'
  const midSnap = { text: 'ac', caret: 2, editorNode: 10 };
  const midExtracted = extractBatchActualSlice(midSnap, anchor, '', 0, uncroppedPrev);
  assert.deepEqual(midExtracted, { actualSlice: 'ac', docStart: 0 });
  assert.deepEqual(
    planBatchRecovery({ actualSlice: 'ac', expectedSlice: 'abc', beforeSlice: '', braille: false }),
    { kind: 'heal', reactionDelayMs: 280, backspaces: 1, text: 'bc' },
  );

  // Tail drop: 'abc' -> 'ab'
  assert.deepEqual(
    planBatchRecovery({ actualSlice: 'ab', expectedSlice: 'abc', beforeSlice: '', braille: false }),
    { kind: 'append', backspaces: 0, text: 'c' },
  );

  // Dropped backspace: before='r', actual='r', expected=''
  assert.deepEqual(
    planBatchRecovery({ actualSlice: 'r', expectedSlice: '', beforeSlice: 'r', braille: false }),
    { kind: 'heal', reactionDelayMs: 280, backspaces: 1, text: '' },
  );

  // Safety blocks: >8 chars, newline, autocorrect-sensitive symbol, foreign text
  assert.equal(
    planBatchRecovery({ actualSlice: 'x123456789', expectedSlice: 'a123456789', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: 'a\nb', expectedSlice: 'ax\nb', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: 'x"y', expectedSlice: 'a"y', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: 'zz', expectedSlice: 'abc', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );

  // Cropped Braille extraction with unique >= 16-char overlap left of lowWatermark
  const known = 'Unique leading context before batch. '; // 37 chars
  const croppedSnap = {
    text: known.slice(12) + 'wrd',
    caret: known.length - 12 + 3,
    editorNode: 10,
    canvasPosition: '1:100:40',
    brailleParagraphs: true,
  };
  const croppedExtracted = extractBatchActualSlice(croppedSnap, anchor, known, known.length, { start: 10, end: known.length });
  assert.deepEqual(croppedExtracted, { actualSlice: 'wrd', docStart: 12 });

  // Repeated overlap must reject extraction
  const repeated = '0123456789abcdef'.repeat(2);
  const repeatedSnap = {
    text: repeated.slice(16) + 'wrd',
    caret: 19,
    editorNode: 10,
    canvasPosition: '1:100:40',
    brailleParagraphs: true,
  };
  assert.equal(
    extractBatchActualSlice(repeatedSnap, anchor, repeated, repeated.length, { start: 0, end: repeated.length }),
    undefined,
  );
});

test('compileText revisionLevel presets scale human deletion ratio safely from none to high', () => {
  const essay = [
    'On the first Saturday of October, a group of neighbors walked down to the old ferry landing to find out why the lowest step had disappeared. The day was bright, and the channel looked almost still. Yet the harbor clerk had recorded a water level 14 inches above the mark on the previous Saturday.',
    'Their first plan sounded simple: read the water level every morning at 8, write down the weather, and compare the results at the end of the month. The retired carpenter, Luis, pointed out that the stone beside the steps was loose. A mark on a moving stone could explain almost anything.',
    'During the first week, the new notebook filled with surprises that had little to do with water. On Monday, someone put "calm" in the weather column while a strong wind was blowing on the other side of the wall. Mira suggested leaving the disputed numbers visible instead of erasing them.',
  ].join('\n');

  const nonePlan = compileText(essay, { revisionLevel: 'none', seed: 1 });
  assert.equal(nonePlan.steps.filter((s) => s.kind === 'backspace').length, 0);
  verifyFinalConservation(nonePlan);

  const avgRatioByLevel = {};
  for (const level of ['low', 'normal', 'high']) {
    assert(REVISION_PRESETS[level]);
    let totalBs = 0;
    let totalMultiCharBursts = 0;
    let totalCognitive = 0;
    for (let seed = 1; seed <= 10; seed++) {
      const plan = compileText(essay, { revisionLevel: level, seed: seed * 19 });
      verifyFinalConservation(plan);
      let curBurst = 0;
      let bsCount = 0;
      for (const step of plan.steps) {
        if (step.kind === 'backspace') {
          assert(!step.before.endsWith('\n') && step.before.length > 0);
          const lineLen = step.before.split('\n').at(-1).length;
          assert(lineLen > 3, `Backspace touched line prefix col <= 3: ${JSON.stringify(step.before)}`);
          bsCount++;
          curBurst++;
          if (step.pauseHint === 'cognitive') totalCognitive++;
        } else {
          if (curBurst >= 4) totalMultiCharBursts++;
          assert(curBurst <= 14, `Burst exceeded 14 chars: ${curBurst}`);
          curBurst = 0;
          if (step.source === 'typo') {
            assert(/^[a-zA-Z]$/.test(step.character), `Non-alpha typo step: ${step.character}`);
          }
        }
      }
      if (curBurst >= 4) totalMultiCharBursts++;
      assert(curBurst <= 14);
      totalBs += bsCount;
    }
    const meanRatio = totalBs / (10 * essay.length);
    avgRatioByLevel[level] = meanRatio;
    if (level === 'normal') {
      assert(meanRatio >= 0.085 && meanRatio <= 0.155, `Expected normal ratio in [8.5%, 15.5%], got ${(meanRatio * 100).toFixed(1)}%`);
      assert(totalMultiCharBursts >= 20, `Expected multi-char bursts >= 4 across 10 seeds, got ${totalMultiCharBursts}`);
      assert(totalCognitive >= 20, `Expected cognitive revision pauses across 10 seeds, got ${totalCognitive}`);
    }
  }

  assert(avgRatioByLevel.low < avgRatioByLevel.normal && avgRatioByLevel.normal < avgRatioByLevel.high,
    `Expected low < normal < high, got ${JSON.stringify(avgRatioByLevel)}`);
});

test('inspectDraftMarkup validates draft segments and generates final preview text', () => {
  const valid = inspectDraftMarkup('First [[draft: rough words => clear prose]] end.');
  assert.equal(valid.issue, '');
  assert.equal(valid.draftCount, 1);
  assert.equal(valid.preview, 'First clear prose end.');

  const multiLine = inspectDraftMarkup('[[draft: a\nb => c]]');
  assert.match(multiLine.issue, /换行/);

  const emptySide = inspectDraftMarkup('[[draft:  => c]]');
  assert.match(emptySide.issue, /不能为空/);
});

test('sameCanvasPosition compares page strictly and tolerates <= 2px drift by default', () => {
  assert.equal(parseCanvasPosition('2:140:260')?.page, 2);
  assert.equal(parseCanvasPosition('bad'), undefined);
  assert.equal(sameCanvasPosition(undefined, undefined), true);
  assert.equal(sameCanvasPosition(undefined, '0:24:24'), false);
  assert.equal(sameCanvasPosition('0:24:24', '0:26:22'), true);
  assert.equal(sameCanvasPosition('0:24:24', '0:27:24'), false);
  assert.equal(sameCanvasPosition('0:24:24', '1:24:24'), false);
});

test('detectDraftBreakpoint matches uncropped, smart-quote/NBSP, checkpoint-assisted, and cropped unique tails', () => {
  const fullDraft = 'Prompt line?\n' +
    'Actually starts here with "smart quotes" and clear phrasing. ' +
    'Then [[draft: rough middle => polished middle]] continues smoothly into the final sentence.';
  const finalPreview = inspectDraftMarkup(fullDraft).preview;
  assert(!finalPreview.includes('[[draft:'));

  // 1. Uncropped prefix with preceding prompt text, curly quotes, and trailing Braille NBSP
  const prefixLen = 'Prompt line?\nActually starts here with "smart quotes" and '.length;
  const docLeft = 'Question 1 header\nPrompt line?\nActually starts here with \u201Csmart quotes\u201D and\u00a0';
  const match = detectDraftBreakpoint({
    docLeft,
    rawDraft: fullDraft,
    draftMarkup: true,
    fileId: 'doc-1',
    documentTab: 't.0',
  });
  assert(match);
  assert.equal(match.skipChars, prefixLen);
  assert.equal(match.remainingChars, finalPreview.length - prefixLen);
  assert.equal(match.alreadyComplete, false);
  assert.equal(match.matchedCheckpoint, false);

  // 2. Checkpoint enables short match on matching fileId/documentTab + finalText, ignored on different doc or draft
  const shortDraft = 'Short answer text.';
  const shortCp = { fileId: 'doc-1', documentTab: 't.0', finalText: shortDraft, confirmedText: 'Short ' };
  const cpMatch = detectDraftBreakpoint({
    docLeft: 'Heading\nShort ',
    rawDraft: shortDraft,
    draftMarkup: true,
    checkpoint: shortCp,
    fileId: 'doc-1',
    documentTab: 't.0',
  });
  assert(cpMatch);
  assert.equal(cpMatch.skipChars, 6);
  assert.equal(cpMatch.matchedCheckpoint, true);

  const wrongDraft = detectDraftBreakpoint({
    docLeft: 'Heading\nShort ',
    rawDraft: 'Short completely different essay.',
    draftMarkup: true,
    checkpoint: shortCp,
    fileId: 'doc-1',
    documentTab: 't.0',
  });
  assert.equal(wrongDraft, null);

  const wrongDoc = detectDraftBreakpoint({
    docLeft: 'Heading\nShort ',
    rawDraft: shortDraft,
    draftMarkup: true,
    checkpoint: shortCp,
    fileId: 'doc-other',
    documentTab: 't.0',
  });
  assert.equal(wrongDoc, null);

  // 3. Cropped Braille window unique tail match (rejects non-cropped docs with differing opening)
  const longEssay = 'Introductory paragraph explaining the background in detail. ' +
    'Second unique section covering thermal equilibrium and radiative balance across continents. ' +
    'Final concluding remarks for the reader.';
  const cutAt = 'Introductory paragraph explaining the background in detail. Second unique section covering thermal equilibrium '.length;
  const croppedDocLeft = longEssay.slice(20, cutAt);
  const croppedMatch = detectDraftBreakpoint({
    docLeft: croppedDocLeft,
    rawDraft: longEssay,
    draftMarkup: true,
  });
  assert(croppedMatch);
  assert.equal(croppedMatch.skipChars, cutAt);

  const differentOpening = 'Completely unrelated opening sentence in this document. ' +
    'Final concluding remarks for the reader.';
  assert.equal(detectDraftBreakpoint({
    docLeft: differentOpening,
    rawDraft: longEssay,
    draftMarkup: true,
  }), null);

  // 4. Ambiguous repeated pattern in cropped readback safely returns null unless checkpoint disambiguates
  const repeated = 'Introductory sentence here. ' + 'Alpha bravo charlie delta echo. '.repeat(3);
  assert.equal(detectDraftBreakpoint({
    docLeft: 'Alpha bravo charlie delta echo. ',
    rawDraft: repeated,
    draftMarkup: true,
  }), null);

  // 5. Already complete draft sets alreadyComplete = true
  const doneMatch = detectDraftBreakpoint({
    docLeft: 'Title\n' + shortDraft,
    rawDraft: shortDraft,
    draftMarkup: true,
  });
  assert(doneMatch);
  assert.equal(doneMatch.alreadyComplete, true);
  assert.equal(doneMatch.remainingChars, 0);

  // 6. Linear-time O(N + M) performance on 64k repeated-space input with trailing mismatch
  const hugeSpaces = ' '.repeat(64_000);
  const t0 = performance.now();
  const hugeMatch = detectDraftBreakpoint({
    docLeft: hugeSpaces + 'x',
    rawDraft: hugeSpaces + 'y',
    draftMarkup: false,
  });
  const elapsedMs = performance.now() - t0;
  assert.equal(hugeMatch, null);
  assert(elapsedMs < 250, `Expected linear-time <250ms, took ${elapsedMs}ms`);
});

test('sliceDraftAfterFinalChars preserves [[draft: ... => ...]] markup after breakpoint and conserves final preview', () => {
  const raw = 'First [[draft: old => new]] middle [[draft: rough => final]] tail.';
  const fullPreview = inspectDraftMarkup(raw).preview; // "First new middle final tail."

  // Slice strictly before second draft segment
  const beforeSecond = sliceDraftAfterFinalChars(raw, 'First new '.length, true);
  assert.equal(beforeSecond, 'middle [[draft: rough => final]] tail.');
  assert.equal(inspectDraftMarkup(beforeSecond).preview, fullPreview.slice('First new '.length));

  // Slice inside first draft final text
  const insideFirst = sliceDraftAfterFinalChars(raw, 'First n'.length, true);
  assert.equal(insideFirst, 'ew middle [[draft: rough => final]] tail.');
  assert.equal(inspectDraftMarkup(insideFirst).preview, fullPreview.slice('First n'.length));

  // Slice to completion returns empty string
  assert.equal(sliceDraftAfterFinalChars(raw, fullPreview.length, true), '');
});
