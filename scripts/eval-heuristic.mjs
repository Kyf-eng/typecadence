import { readFileSync } from 'node:fs';
import { HeuristicRhythmProvider } from '../src/rhythm.ts';

const payload = JSON.parse(readFileSync(0, 'utf8'));
const provider = new HeuristicRhythmProvider();

const results = [];
for (const item of payload.sequences) {
  const timings = await provider.predictTimings(item.steps, {
    seed: item.seed ?? 42,
    targetWpm: item.target_wpm ?? 60,
  });
  results.push({
    iki_ms: timings.map((t) => t.ikiMs),
    dwell_ms: timings.map((t) => t.dwellMs),
  });
}

process.stdout.write(`${JSON.stringify({ results })}\n`);
