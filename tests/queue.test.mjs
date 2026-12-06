import assert from 'node:assert/strict';
import test from 'node:test';
import {
  activeQueueItem,
  addQueueItem,
  createDefaultQueueState,
  extractCursorContext,
  nextPendingQueueItem,
  normalizeQueueState,
  removeQueueItem,
  selectQueueItem,
  splitActiveQueueItem,
  splitQueueText,
} from '../src/queue.ts';

test('extractCursorContext keeps short context, trims empty prompt lines, and merges short trailing labels', () => {
  const short = extractCursorContext(
    'Previous long answer from Q1 that should stay out.\nExplain why photosynthesis converts light into chemical energy.\n\n',
    ' next text',
  );
  assert.equal(short.contextBefore, 'Previous long answer from Q1 that should stay out.\nExplain why photosynthesis converts light into chemical energy.\n\n');
  assert.equal(short.contextAfter, ' next text');
  assert.equal(short.promptSnippet, 'Explain why photosynthesis converts light into chemical energy.');

  const labeled = extractCursorContext('Explain the water cycle in detail.\nQ2:\n  \n', '');
  assert.equal(labeled.promptSnippet, 'Explain the water cycle in detail.\nQ2:');
});

test('extractCursorContext truncates long context without splitting surrogate pairs', () => {
  // 119 ASCII chars + 1 surrogate-pair emoji (2 UTF-16 units) + 5 trailing chars -> boundary lands inside emoji if unchecked
  const prefix = 'a'.repeat(50) + '🙂' + 'b'.repeat(119);
  const after = 'c'.repeat(79) + '🙂' + 'd'.repeat(20);
  const result = extractCursorContext(prefix, after);

  assert(result.contextBefore.length <= 120);
  assert(!/[\uD800-\uDBFF]$/.test(result.contextBefore) && !/^[\uDC00-\uDFFF]/.test(result.contextBefore));
  assert.equal(result.contextBefore, 'b'.repeat(119));

  assert(result.contextAfter.length <= 80);
  assert(!/[\uD800-\uDBFF]$/.test(result.contextAfter) && !/^[\uDC00-\uDFFF]/.test(result.contextAfter));
  assert.equal(result.contextAfter, 'c'.repeat(79));

  const longPrompt = 'Prompt '.repeat(45);
  const clamped = extractCursorContext(longPrompt, '');
  assert(clamped.promptSnippet.length <= 240);
  assert(clamped.promptSnippet.endsWith('…'));
});

test('splitQueueText handles CRLF, blank segments, whitespace trimming, and single-block fallback', () => {
  assert.deepEqual(splitQueueText(''), []);
  assert.deepEqual(splitQueueText('  \r\n --- \r\n \n --- \n  '), []);
  assert.deepEqual(splitQueueText('Single answer without separator.\nSecond line.'), [
    'Single answer without separator.\nSecond line.',
  ]);
  assert.deepEqual(splitQueueText('Keep inline a---b intact.'), ['Keep inline a---b intact.']);

  const multi = [
    '',
    'First paragraph.',
    'Second line of first.',
    '',
    '---',
    '   ',
    '  ---  ',
    '\r',
    'Second answer.',
    '---',
    '',
  ].join('\r\n');
  assert.deepEqual(splitQueueText(multi), [
    'First paragraph.\nSecond line of first.',
    'Second answer.',
  ]);
});

test('queue state operations manage cards, labels, split replacement, and next pending lookup', () => {
  let queue = createDefaultQueueState('queue');
  assert.equal(queue.items.length, 1);
  assert.equal(activeQueueItem(queue).label, 'Q1');

  queue = addQueueItem(queue);
  assert.equal(queue.items.length, 2);
  assert.equal(activeQueueItem(queue).label, 'Q2');

  const split = splitActiveQueueItem(queue, 'Answer 2A\n---\nAnswer 2B');
  assert.equal(split.splitCount, 2);
  queue = split.state;
  assert.deepEqual(queue.items.map((item) => [item.label, item.text]), [
    ['Q1', ''],
    ['Q2', 'Answer 2A'],
    ['Q3', 'Answer 2B'],
  ]);

  queue.items[0].status = 'done';
  queue = selectQueueItem(queue, queue.items[1].id);
  queue.items[1].status = 'done';
  assert.equal(nextPendingQueueItem(queue)?.label, 'Q3');

  queue = removeQueueItem(queue, queue.items[0].id);
  assert.deepEqual(queue.items.map((item) => item.label), ['Q1', 'Q2']);
  assert.equal(removeQueueItem(normalizeQueueState({ mode: 'queue', items: [{ id: 'only', text: 'x' }] }), 'only').items.length, 1);
});
