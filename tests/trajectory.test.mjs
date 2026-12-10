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

test('cropped Braille overlaps must be unique after normalizing spaces and quotes', () => {
  for (const [originalText, croppedText] of [
    ['This same sentence. X More prose. This same sentence.\u00a0', 'This same sentence. X'],
    ['This “same sentence.” X More prose. This "same sentence." ', 'This "same sentence." X'],
  ]) {
    const caret = originalText.length;
    const original = { text: originalText, caret, editorNode: 12, canvasPosition: '0:120:40', brailleParagraphs: true };
    const anchor = anchorAt(original);
    const previous = { start: 0, end: caret };
    const crop = { ...original, text: croppedText, caret: croppedText.length, canvasPosition: '1:80:40' };
    assert.equal(anchor.brailleParagraphs, true);
    assert.equal(matchWindow(crop, anchor, 'X', previous, '', caret), undefined);
    assert.equal(extractBatchActualSlice(crop, anchor, '', caret, previous), undefined);

    const full = { ...original, text: originalText + 'X', caret: caret + 1 };
    assert.deepEqual(matchWindow(full, anchor, 'X', previous, '', caret), { start: 0, end: caret + 1 });
    assert.deepEqual(extractBatchActualSlice(full, anchor, '', caret, previous), { actualSlice: 'X', docStart: 0 });
  }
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
    brailleCropped: true,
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

test('Braille boundary spaces allow bidirectional NBSP <-> ASCII space around insertion while protecting distant text', () => {
  // 1. Trailing 1-space NBSP at left boundary normalized to ASCII space after first word
  const anchor1 = anchorAt({ text: 'questions.\u00a0', caret: 11, editorNode: 14, brailleParagraphs: true });
  const after1 = { text: 'questions. We', caret: 13, editorNode: 14, brailleParagraphs: true };
  assert.equal(matchesBody(after1, anchor1, 'We'), true);
  assert.equal(matchesBody({ ...after1, brailleParagraphs: false }, anchor1, 'We'), false);
  assert.deepEqual(
    extractBatchActualSlice(after1, anchor1, '', 11, { start: 0, end: 11 }),
    { actualSlice: 'We', docStart: 0 },
  );

  // 2. Trailing 2 spaces (' \u00a0' <-> '\u00a0 ' / '  ') + right boundary leading space
  const anchor2 = anchorAt({
    text: 'questions. \u00a0\u00a0after',
    caret: 12,
    editorNode: 14,
    brailleParagraphs: true,
  });
  const after2 = {
    text: 'questions.\u00a0 We\u00a0\u00a0after',
    caret: 15,
    editorNode: 14,
    brailleParagraphs: true,
  };
  assert.equal(matchesBody(after2, anchor2, 'We '), true);
  assert.equal(describeDifference(after2, anchor2, 'We '), undefined);
  assert.equal(
    describeDifference({ ...after2, text: 'questions.\u00a0 Wx\u00a0\u00a0after' }, anchor2, 'We '),
    '新增正文第 2 个字符起有差异。预期 "e "，实际读到 "x\u00a0"。请检查 Docs 自动更正和替换设置。',
  );
  assert.deepEqual(
    extractBatchActualSlice(
      { ...after2, text: 'questions.\u00a0 W\u00a0after', caret: 13 },
      anchor2,
      '',
      12,
      { start: 0, end: anchor2.left.length + anchor2.right.length },
    ),
    { actualSlice: 'W', docStart: 0 },
  );

  // 3. Cropped Braille window with boundary NBSP flip on both left prefix and right tail
  const longLeft = 'Unique paragraph prefix before questions. \u00a0';
  const longRight = '\u00a0after remaining tail';
  const croppedAnchor = anchorAt({
    text: longLeft + longRight,
    caret: longLeft.length,
    editorNode: 14,
    canvasPosition: '0:120:40',
    brailleParagraphs: true,
  });
  const croppedSnap = {
    text: longLeft.slice(10).replace(' \u00a0', '\u00a0 ') + 'Wx' + '\u00a0after',
    caret: longLeft.length - 10 + 2,
    editorNode: 14,
    canvasPosition: '1:80:40',
    brailleParagraphs: true,
  };
  assert.deepEqual(
    extractBatchActualSlice(
      croppedSnap,
      croppedAnchor,
      '',
      longLeft.length,
      { start: 5, end: longLeft.length + longRight.length },
    ),
    { actualSlice: 'Wx', docStart: 10 },
  );

  // 4. Distant NBSP outside boundary remains strictly rejected
  assert.equal(
    matchesBody(
      { text: 'Far\u00a0away questions. We', caret: 22, editorNode: 14, brailleParagraphs: true },
      anchorAt({ text: 'Far away questions.\u00a0', caret: 20, editorNode: 14, brailleParagraphs: true }),
      'We',
    ),
    false,
  );
});

test('planBatchRecovery allows harmless word-final period while blocking ellipsis, decimals, lists, and domains', () => {
  // Harmless word-final period: unfold. -> unfol.
  assert.deepEqual(
    planBatchRecovery({ actualSlice: 'unfol.', expectedSlice: 'unfold.', beforeSlice: '', braille: false }),
    { kind: 'heal', reactionDelayMs: 280, backspaces: 1, text: 'd.' },
  );

  // Dangerous period shapes must remain blocked to reconcile
  assert.equal(
    planBatchRecovery({ actualSlice: 'en..', expectedSlice: 'end..', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: '1.', expectedSlice: '12.', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: 'a.cm', expectedSlice: 'a.com', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: '.', expectedSlice: 'a.', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
  assert.equal(
    planBatchRecovery({ actualSlice: 'http://a.', expectedSlice: 'http://b.', beforeSlice: '', braille: false }).kind,
    'reconcile',
  );
});

test('detectDraftBreakpoint supports typographic punctuation, full-scan L2 alignment, back-deletion, L3 tail, L4 cursorInMiddle, and 64k non-ws perf', () => {
  // 1. Typographic dash/ellipsis normalization
  const typoPunctDraft = 'First point -- clear... and wait - done. Next sentence follows.';
  const punctMatch = detectDraftBreakpoint({
    docLeft: 'First point \u2014 clear\u2026 and wait \u2013 done.',
    rawDraft: typoPunctDraft,
    draftMarkup: false,
  });
  assert(punctMatch);
  assert.equal(punctMatch.matchMode, 'exact');
  assert.equal(punctMatch.skipChars, 'First point -- clear... and wait - done.'.length);

  // 2. Trailing 1-2 spaces absorbed after user deletion
  const spaceDraft = 'Hello world today\nSecond paragraph starts here.';
  const spaceMatch = detectDraftBreakpoint({
    docLeft: 'Hello world today  ',
    rawDraft: spaceDraft,
    draftMarkup: false,
  });
  assert(spaceMatch);
  assert.equal(spaceMatch.skipChars, 'Hello world today'.length);

  // 3. L2 full-scan alignment with prompt header + 1-2 mid-text diffs + user back-deletion
  const essay = 'The architecture of local neural timing models keeps inference private inside the browser. ' +
    'Each keystroke batch verifies against the live accessibility tree before moving forward. ' +
    'Careful recovery handles brief rendering delays without duplicating characters.';
  const docWithEdits = 'Question 1: Explain local typing safety.\n' +
    'The architecture of local nurral timing models keeps inference private inside the browser. ' +
    'Each keystroke batch verifis against the live accessibility';
  const expectedCut = ('The architecture of local neural timing models keeps inference private inside the browser. ' +
    'Each keystroke batch verifies against the live accessibility').length;
  const aligned = detectDraftBreakpoint({
    docLeft: docWithEdits,
    rawDraft: essay,
    draftMarkup: false,
  });
  assert(aligned);
  assert.equal(aligned.matchMode, 'aligned');
  assert.equal(aligned.skipChars, expectedCut);
  assert(aligned.inexactChars && aligned.inexactChars > 0);

  // 4. Checkpoint back-deletion below cpLen with preceding prompt text (e.g. 20 chars -> 12 chars)
  const cpDraft = 'Answer starts cleanly and continues.';
  const cpObj = {
    fileId: 'doc-cp',
    documentTab: 't.0',
    finalText: cpDraft,
    confirmedText: cpDraft.slice(0, 20),
  };
  const backDelMatch = detectDraftBreakpoint({
    docLeft: 'Prompt question line:\n' + cpDraft.slice(0, 12),
    rawDraft: cpDraft,
    draftMarkup: false,
    checkpoint: cpObj,
    fileId: 'doc-cp',
    documentTab: 't.0',
  });
  assert(backDelMatch);
  assert.equal(backDelMatch.skipChars, 12);
  assert.equal(backDelMatch.matchedCheckpoint, false);

  // 5. L3 cropped Braille window (first ~100 chars cropped off) with an earlier typo inside the cropped window
  const croppedWithTypo = 'browser. Each keystrke batch verifies against the live accessibility ';
  const l3Match = detectDraftBreakpoint({
    docLeft: croppedWithTypo,
    rawDraft: essay,
    draftMarkup: false,
    brailleParagraphs: true,
    canvasPosition: '1:100:96',
  });
  assert(l3Match);
  assert.equal(l3Match.matchMode, 'tail');
  assert.equal(
    l3Match.skipChars,
    ('The architecture of local neural timing models keeps inference private inside the browser. ' +
      'Each keystroke batch verifies against the live accessibility ').length,
  );

  // 6. L4 cursorInMiddle flag when docRight overlaps remaining draft
  const midCursorMatch = detectDraftBreakpoint({
    docLeft: 'The architecture of local neural timing models keeps ',
    docRight: 'inference private inside the browser.',
    rawDraft: essay,
    draftMarkup: false,
  });
  assert(midCursorMatch);
  assert.equal(midCursorMatch.cursorInMiddle, true);
  assert.equal(midCursorMatch.remainderAlreadyPresent, undefined);

  const endCursorMatch = detectDraftBreakpoint({
    docLeft: 'The architecture of local neural timing models keeps ',
    docRight: '\nUnrelated notes below.',
    rawDraft: essay,
    draftMarkup: false,
  });
  assert(endCursorMatch);
  assert.equal(endCursorMatch.cursorInMiddle, undefined);

  // 7. 64k repeated non-whitespace pattern must reject quickly in O(N + M)
  const hugePattern = 'abcdefgh'.repeat(8000);
  const t0 = performance.now();
  const hugePatternMatch = detectDraftBreakpoint({
    docLeft: hugePattern + 'x',
    rawDraft: hugePattern + 'y',
    draftMarkup: false,
  });
  const elapsedMs = performance.now() - t0;
  assert.equal(hugePatternMatch, null);
  assert(elapsedMs < 250, `Expected linear-time <250ms, took ${elapsedMs}ms`);
});

test('detectDraftBreakpoint prefers L2 over weak checkpoint suffix, blocks ambiguous exact matches, blocks repeated L3 spans, and warns on short full remainders', () => {
  // P1 #1: Weak checkpoint suffix ("The ") must not preempt L2 full alignment at offset 83
  const p1Draft = 'The quick brown fox jumps over the lazy dog. Then it continued smoothly toward The end of the story.';
  const p1DocLeft = 'The quikc brown fox jumps over the lazy dog. Then it continued smoothly toward The ';
  const p1Match = detectDraftBreakpoint({
    docLeft: p1DocLeft,
    rawDraft: p1Draft,
    draftMarkup: false,
    checkpoint: {
      fileId: 'doc-weak-cp',
      documentTab: 't.0',
      finalText: p1Draft,
      confirmedText: 'The quick brown fox jumps over the lazy dog.',
    },
    fileId: 'doc-weak-cp',
    documentTab: 't.0',
  });
  assert(p1Match);
  assert.equal(p1Match.matchMode, 'aligned');
  assert.equal(p1Match.skipChars, 'The quick brown fox jumps over the lazy dog. Then it continued smoothly toward The '.length);

  // P1 #2: Ambiguous L1 exact match in cropped readback must not fall through to L2 and pick first match
  const ambiguousDraft = 'Part one. Shared sentence that appears twice in the draft. ' +
    'Part two. Shared sentence that appears twice in the draft. Final ending.';
  const ambiguousMatch = detectDraftBreakpoint({
    docLeft: 'Shared sentence that appears twice in the draft.',
    rawDraft: ambiguousDraft,
    draftMarkup: false,
  });
  assert.equal(ambiguousMatch, null);

  // P2 #4: L3 tail prefix alignment must not reuse a single draft span across repeated doc occurrences
  const repeatedDoc = 'Observe. '.repeat(8) + 'Unique closing sentence at the very end.';
  const singleCopyDraft = 'Intro text here. Observe. Middle section. Unique closing sentence at the very end.';
  assert.equal(detectDraftBreakpoint({
    docLeft: repeatedDoc,
    rawDraft: singleCopyDraft,
    draftMarkup: false,
    brailleCropped: true,
  }), null);

  // P2 #5: Short full remainder right after caret triggers cursorInMiddle, while partial word prefix does not
  const shortRemDraft = 'First sentence is complete. End.';
  const shortRemMatch = detectDraftBreakpoint({
    docLeft: 'First sentence is complete. ',
    docRight: 'End.',
    rawDraft: shortRemDraft,
    draftMarkup: false,
  });
  assert(shortRemMatch);
  assert.equal(shortRemMatch.cursorInMiddle, true);
  assert.equal(shortRemMatch.remainderAlreadyPresent, true);
  assert.equal(shortRemMatch.alreadyComplete, false);

  const nonWordBoundaryMatch = detectDraftBreakpoint({
    docLeft: 'First sentence is complete. ',
    docRight: 'another paragraph below.',
    rawDraft: 'First sentence is complete. a',
    draftMarkup: false,
  });
  assert(nonWordBoundaryMatch);
  assert.equal(nonWordBoundaryMatch.cursorInMiddle, undefined);
  assert.equal(nonWordBoundaryMatch.remainderAlreadyPresent, undefined);
});

test('detectDraftBreakpoint rejects a prompt echo without a cropped read or an aligned lead-in', () => {
  const rawDraft = 'Here is my answer about why climate change matters today.\nFirst, consider sea levels.';
  const options = { docLeft: 'Explain why climate change matters today.\n', rawDraft, draftMarkup: false };
  assert.equal(detectDraftBreakpoint({ ...options, brailleParagraphs: false }), null);
  assert.equal(detectDraftBreakpoint({ ...options, brailleParagraphs: true, canvasPosition: '0:80:40' }), null);
  assert.equal(detectDraftBreakpoint({ ...options, brailleCropped: true }), null);
  assert.equal(detectDraftBreakpoint({
    ...options,
    fileId: 'doc-prompt',
    documentTab: 't.0',
    checkpoint: { fileId: 'doc-prompt', documentTab: 't.0', finalText: rawDraft, confirmedText: rawDraft.slice(0, 58) },
  }), null);
});

test('detectDraftBreakpoint uses the checkpoint to disambiguate fuzzy repeated passages', () => {
  const sentence = 'Shared sentence that appears twice in the draft.';
  const docLeft = 'Shared sentence that apears twice in the draft.';
  const identity = { fileId: 'doc-repeat', documentTab: 't.0' };
  for (const gap of [' Part two. ', ' Part two. ' + 'Unrelated material between the two copies. '.repeat(10)]) {
    const throughSecond = sentence + gap + sentence;
    for (const ending of ['', ' This sentence is still unwritten.']) {
      const rawDraft = throughSecond + ending;
      const options = { ...identity, docLeft, rawDraft, draftMarkup: false };
      assert.equal(detectDraftBreakpoint(options), null);
      assert.equal(detectDraftBreakpoint({ ...options, brailleCropped: true }), null);

      const checkpoint = { ...identity, finalText: rawDraft, confirmedText: throughSecond };
      const atCheckpoint = detectDraftBreakpoint({ ...options, checkpoint });
      assert.equal(atCheckpoint?.skipChars, throughSecond.length);
      assert.equal(atCheckpoint?.matchedCheckpoint, true);
      assert.equal(atCheckpoint?.alreadyComplete, ending === '');

      const beforeSecond = { ...checkpoint, confirmedText: sentence + gap };
      const afterCheckpoint = detectDraftBreakpoint({ ...options, checkpoint: beforeSecond });
      assert.equal(afterCheckpoint?.skipChars, throughSecond.length);
      assert.equal(afterCheckpoint?.matchedCheckpoint, false);

      const beforeBoth = { ...checkpoint, confirmedText: sentence.slice(0, 16) };
      assert.equal(detectDraftBreakpoint({ ...options, checkpoint: beforeBoth }), null);
    }
  }
});

test('detectDraftBreakpoint prefers a stronger live alignment after back-deletion through a repeated ending', () => {
  const rawDraft = 'We read all the meeting notes together. All done. Next: All done. More follows.';
  const identity = { fileId: 'doc-stale-checkpoint', documentTab: 't.0' };
  const match = detectDraftBreakpoint({
    ...identity,
    docLeft: 'We read all the meeting notes togethex. All done.',
    rawDraft,
    draftMarkup: false,
    checkpoint: { ...identity, finalText: rawDraft, confirmedText: rawDraft.slice(0, 65) },
  });
  assert.equal(match?.skipChars, 49);
  assert.equal(match?.matchMode, 'aligned');
  assert.equal(match?.matchedCheckpoint, false);
});

test('detectDraftBreakpoint aligns the full read when an exact suffix repeats the draft opening', () => {
  const rawDraft = 'First consider the cost. The figures are clear. First consider the cost. Another issue follows.';
  const doc = 'First consider the cost. The figurs are clear. First consider the cost.';
  for (const [spaces, skipChars] of [['  ', 72], ['', 72], [' ', 73]]) {
    const match = detectDraftBreakpoint({ docLeft: doc + spaces, rawDraft, draftMarkup: false });
    assert.equal(match?.skipChars, skipChars);
    assert.equal(match?.matchMode, 'aligned');
  }
});

test('detectDraftBreakpoint preserves a draft-markup correction that has not been typed', () => {
  const temporary = 'This sentnce has a long ending in common.';
  const corrected = 'This sentence has a long ending in common.';
  const identity = { fileId: 'doc-revision', documentTab: 't.0' };
  for (const ending of ['', ' The next sentence follows.']) {
    const options = {
      ...identity,
      docLeft: temporary,
      rawDraft: `[[draft: ${temporary} => ${corrected}]]${ending}`,
      draftMarkup: true,
      brailleCropped: true,
    };
    const checkpoint = { ...identity, finalText: corrected + ending, confirmedText: temporary };
    assert.equal(detectDraftBreakpoint({ ...options, checkpoint }), null);
    assert.equal(detectDraftBreakpoint({ ...options, docLeft: 'Question\n' + temporary, checkpoint }), null);
    assert.equal(detectDraftBreakpoint(options), null);

    const completedCorrection = detectDraftBreakpoint({ ...options, docLeft: corrected, checkpoint });
    assert.equal(completedCorrection?.skipChars, corrected.length);
    assert.equal(completedCorrection?.alreadyComplete, ending === '');
  }
});

test('detectDraftBreakpoint preserves partially typed or backspaced draft markup', () => {
  const temporary = 'This sentnce has a long ending in common.';
  const corrected = 'This sentence has a long ending in common.';
  const correctedPrefix = 'This sentence has a long';
  for (const lead of ['', 'Lead sentence. ']) {
    for (const ending of ['', ' The next sentence follows.']) {
      const options = {
        rawDraft: `${lead}[[draft: ${temporary} => ${corrected}]]${ending}`,
        draftMarkup: true,
        brailleCropped: true,
      };
      assert.equal(detectDraftBreakpoint({ ...options, docLeft: 'This sentnce has a long' }), null);
      assert.equal(detectDraftBreakpoint({ ...options, docLeft: lead + 'This sentnce has a long' }), null);
      assert.equal(detectDraftBreakpoint({ ...options, docLeft: lead + correctedPrefix })?.skipChars,
        lead.length + correctedPrefix.length);
      assert.equal(detectDraftBreakpoint({ ...options, docLeft: correctedPrefix })?.skipChars,
        lead.length + correctedPrefix.length);
    }
  }

  const lead = 'The opening statement establishes the context of the discussion. ';
  assert.equal(detectDraftBreakpoint({
    docLeft: lead + 'tast last',
    rawDraft: `${lead}[[draft: tast last word => test last word]]`,
    draftMarkup: true,
  }), null);

  // A completed correction can contain the temporary phrase as a suffix.
  const correctedEnding = 'Let us leave after the summer break.';
  const match = detectDraftBreakpoint({
    docLeft: lead.replace('statement', 'statment') + correctedEnding,
    rawDraft: `${lead}[[draft: leave after the summer break. => ${correctedEnding}]] The next sentence follows.`,
    draftMarkup: true,
  });
  assert.equal(match?.skipChars, lead.length + correctedEnding.length);
  assert.equal(match?.matchMode, 'aligned');
});

test('detectDraftBreakpoint detects a full remainder ending in whitespace', () => {
  for (const [docLeft, remainder] of [['First sentence is complete. ', 'End.\n'], ['First line done.', '\n']]) {
    const match = detectDraftBreakpoint({
      docLeft,
      docRight: remainder + 'Next paragraph',
      rawDraft: docLeft + remainder,
      draftMarkup: false,
    });
    assert.equal(match?.skipChars, docLeft.length);
    assert.equal(match?.remainderAlreadyPresent, true);
    assert.equal(match?.cursorInMiddle, true);
  }
});

test('detectDraftBreakpoint honors a short exact checkpoint beside an existing word', () => {
  const rawDraft = ' with extra';
  const identity = { fileId: 'doc-short-checkpoint', documentTab: 't.0' };
  const options = { ...identity, docLeft: 'Answer with', rawDraft, draftMarkup: false };
  const checkpoint = { ...identity, finalText: rawDraft, confirmedText: ' with' };
  const match = detectDraftBreakpoint({ ...options, checkpoint });
  assert.equal(match?.skipChars, 5);
  assert.equal(match?.matchedCheckpoint, true);
  assert.equal(detectDraftBreakpoint({ ...options, checkpoint: { ...checkpoint, confirmedText: ' with extra' } }), null);
});

test('detectDraftBreakpoint scores a short lead-in before a cropped Braille tail', () => {
  const opening = 'An earlier paragraph sets the scene and establishes the context for the next page.\nIt had happened ';
  const tail = ' the lantern flickered as distant thunder rolled across the abandoned railway station.';
  const written = opening + 'before:' + tail;
  const rawDraft = written + ' More remains to be written.';
  const identity = { fileId: 'doc-cropped-lead', documentTab: 't.0' };
  const options = {
    ...identity,
    docLeft: 'before;' + tail, // Six matching characters, a typo, then the 86-character tail.
    rawDraft,
    draftMarkup: false,
    brailleParagraphs: true,
    canvasPosition: '1:80:40',
  };
  for (const checkpoint of [undefined, { ...identity, finalText: rawDraft, confirmedText: written }]) {
    const match = detectDraftBreakpoint({ ...options, checkpoint });
    assert.equal(match?.skipChars, written.length);
    assert.equal(match?.matchMode, 'tail');
    assert.equal(match?.matchedCheckpoint, Boolean(checkpoint));
  }
});

test('detectDraftBreakpoint requires a whole word for a short fuzzy tail', () => {
  const opening = 'A long identical opening establishes enough evidence for alignment, before we begin ';
  const options = { docLeft: opening + 'slow prep', draftMarkup: false };
  assert.equal(detectDraftBreakpoint({ ...options, rawDraft: opening + 'fast preparation follows.' }), null);
  const wholeWord = detectDraftBreakpoint({ ...options, rawDraft: opening + 'fast prep follows.' });
  assert.equal(wholeWord?.afterHead, ' follows.');
});

test('detectDraftBreakpoint promptly rejects overlapping exact matches after trimming a trailing space', () => {
  const options = { docLeft: 'a'.repeat(32_000) + ' ', rawDraft: 'a'.repeat(64_000), draftMarkup: false };
  const start = performance.now();
  const match = detectDraftBreakpoint(options);
  const elapsed = performance.now() - start;
  assert.equal(match, null);
  assert(elapsed < 50, `Expected <50ms, took ${elapsed}ms`);
});

test('planBatchRecovery checks nextChar after batch boundary before retrying period', () => {
  // P2 #6: Domain separator across batch boundary ("example." followed by "c" in "example.com") must reconcile
  assert.equal(
    planBatchRecovery({
      actualSlice: 'exmple.',
      expectedSlice: 'example.',
      beforeSlice: '',
      braille: false,
      nextChar: 'c',
    }).kind,
    'reconcile',
  );

  for (const safeNext of [' ', '\n', undefined]) {
    assert.deepEqual(
      planBatchRecovery({
        actualSlice: 'unfol.',
        expectedSlice: 'unfold.',
        beforeSlice: '',
        braille: false,
        nextChar: safeNext,
      }),
      { kind: 'heal', reactionDelayMs: 280, backspaces: 1, text: 'd.' },
    );
  }
});

test('planBatchRecovery combines planned and live neighbors with the confirmed token before a period', () => {
  const base = { actualSlice: 'exmple.', expectedSlice: 'example.', beforeSlice: '', braille: false, nextChar: ' ' };
  assert.equal(planBatchRecovery({ ...base, liveRightChar: 'c' }).kind, 'reconcile');
  assert.equal(planBatchRecovery({ ...base, nextChar: 'c', liveRightChar: ' ' }).kind, 'reconcile');
  assert.equal(planBatchRecovery({ ...base, leftContext: 'Previous sentence. ', liveRightChar: ' ' }).kind, 'heal');

  for (const leftContext of ['https://example.', 'www.example.', 'example.', 'path/', 'name@']) {
    const options = { ...base, actualSlice: 'og.', expectedSlice: 'org.', leftContext };
    assert.equal(planBatchRecovery(options).kind, 'reconcile', leftContext);
    assert.equal(planBatchRecovery({ ...options, actualSlice: 'org' }).kind, 'reconcile', leftContext);
  }
});

test('planBatchRecovery restores a dropped period before a Braille NBSP', () => {
  const options = { actualSlice: 'unfold', expectedSlice: 'unfold.', beforeSlice: '', liveRightChar: '\u00a0' };
  assert.deepEqual(planBatchRecovery({ ...options, braille: true }), { kind: 'append', backspaces: 0, text: '.' });
  assert.equal(planBatchRecovery({ ...options, braille: false }).kind, 'reconcile');
  assert.equal(planBatchRecovery({ ...options, braille: true, liveRightChar: 'c' }).kind, 'reconcile');
});

test('detectDraftBreakpoint preserves pending corrections when live text extends a temporary checkpoint', () => {
  const finalText = 'We have important historical evidence before publishing.';
  const checkpoint = {
    fileId: 'doc-temp-ext',
    documentTab: 't.0',
    finalText,
    confirmedText: 'We have important evidence ',
  };
  assert.equal(detectDraftBreakpoint({
    docLeft: 'We have important evidence b',
    rawDraft: finalText,
    draftMarkup: false,
    checkpoint,
    fileId: 'doc-temp-ext',
    documentTab: 't.0',
  }), null);
  assert.equal(detectDraftBreakpoint({
    docLeft: 'important evidence b',
    rawDraft: finalText,
    draftMarkup: false,
    brailleCropped: true,
    checkpoint,
    fileId: 'doc-temp-ext',
    documentTab: 't.0',
  }), null);
  const corrected = detectDraftBreakpoint({
    docLeft: 'We have important historical evidence',
    rawDraft: finalText,
    draftMarkup: false,
    checkpoint,
    fileId: 'doc-temp-ext',
    documentTab: 't.0',
  });
  assert.equal(corrected?.skipChars, 'We have important historical evidence'.length);
});

test('detectDraftBreakpoint rejects uncropped interior matches without a cropped read or checkpoint', () => {
  const rawDraft = 'My introduction.\nClimate change -- causes and effects\nMy conclusion.';
  const docLeft = 'Climate change \u2014 causes and effects\n';
  assert.equal(detectDraftBreakpoint({
    docLeft,
    rawDraft,
    draftMarkup: false,
    brailleParagraphs: false,
  }), null);
  const cropped = detectDraftBreakpoint({
    docLeft,
    rawDraft,
    draftMarkup: false,
    brailleCropped: true,
  });
  assert.equal(cropped?.skipChars, 'My introduction.\nClimate change -- causes and effects\n'.length);
});

test('detectDraftBreakpoint flags cursorInMiddle when full short document tail begins the remainder', () => {
  const match = detectDraftBreakpoint({
    docLeft: 'First sentence is complete. ',
    docRight: 'End here.',
    rawDraft: 'First sentence is complete. End here. Final notes.',
    draftMarkup: false,
  });
  assert.equal(match?.skipChars, 'First sentence is complete. '.length);
  assert.equal(match?.cursorInMiddle, true);
  assert.equal(match?.remainderAlreadyPresent, undefined);
});
