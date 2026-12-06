// scripts/eval-heuristic.mjs
import { readFileSync } from "node:fs";

// src/trajectory.ts
var printable = /^[\x20-\x7e]$/;
var PRINTABLE_ASCII = Array.from({ length: 95 }, (_, index) => String.fromCharCode(index + 32)).join("");
var DEFAULT_DWELL_MS = 55;
var LEFT_HAND_LETTERS = new Set("qwertasdfgzxcvb".split(""));
var EXPECTED = "Test\nThe plan is clear.";
var characters = (text, initialIki = 155) => Array.from(text, (character, index) => ({
  kind: "character",
  character,
  ikiMs: index === 0 ? initialIki : 155,
  dwellMs: DEFAULT_DWELL_MS
}));
function compilePlan(actions, expected) {
  let inserted = "";
  const steps = actions.map((action) => {
    const before = inserted;
    if (!Number.isFinite(action.ikiMs) || action.ikiMs < 1 || !Number.isFinite(action.dwellMs) || action.dwellMs < 1) {
      throw new Error("Invalid key timing");
    }
    if (action.kind === "backspace") {
      if (!inserted || inserted.endsWith("\n")) throw new Error("Backspace crosses the insertion or line boundary");
      inserted = inserted.slice(0, -1);
    } else if (action.kind === "enter") {
      inserted += "\n";
    } else if (action.kind === "character" && printable.test(action.character)) {
      inserted += action.character;
    } else {
      throw new Error("Unsupported key");
    }
    return { ...action, before, after: inserted };
  });
  if (inserted !== expected || steps.length === 0) throw new Error("Unexpected final text");
  return steps;
}
var prefix = "The pla";
var PLAN = compilePlan([
  ...characters("Tesr", 280),
  { kind: "backspace", ikiMs: 410, dwellMs: 50 },
  ...characters("t"),
  { kind: "enter", ikiMs: 360, dwellMs: DEFAULT_DWELL_MS },
  ...characters(prefix, 480),
  ...Array.from({ length: prefix.length }, (_, index) => ({
    kind: "backspace",
    ikiMs: index === 0 ? 1100 : 145,
    dwellMs: 50,
    ...index === 0 ? { pauseHint: "cognitive" } : {}
  })),
  ...characters("The plan is clear.", 420)
], EXPECTED);
var shiftedDigits = ")!@#$%^&*(";
var punctuation = [
  ["`", "~", "Backquote", 192],
  ["-", "_", "Minus", 189],
  ["=", "+", "Equal", 187],
  ["[", "{", "BracketLeft", 219],
  ["]", "}", "BracketRight", 221],
  ["\\", "|", "Backslash", 220],
  [";", ":", "Semicolon", 186],
  ["'", '"', "Quote", 222],
  [",", "<", "Comma", 188],
  [".", ">", "Period", 190],
  ["/", "?", "Slash", 191]
];
function keyParameters(step) {
  if (step.kind === "backspace") return { key: "Backspace", code: "Backspace", nativeCode: 8, modifiers: 0 };
  if (step.kind === "enter") return { key: "Enter", code: "Enter", nativeCode: 13, modifiers: 0, text: "\r", unmodifiedText: "\r" };
  const character = step.character;
  const upper = character.toUpperCase();
  const key = { key: character, text: character };
  if (/^[A-Z]$/.test(upper)) {
    return {
      ...key,
      code: `Key${upper}`,
      nativeCode: upper.charCodeAt(0),
      modifiers: upper === character ? 8 : 0,
      unmodifiedText: upper.toLowerCase()
    };
  }
  if (character === " ") return { ...key, code: "Space", nativeCode: 32, modifiers: 0, unmodifiedText: " " };
  const shiftedDigit = shiftedDigits.indexOf(character);
  if (/^[0-9]$/.test(character) || shiftedDigit !== -1) {
    const digit = shiftedDigit === -1 ? character : String(shiftedDigit);
    return {
      ...key,
      code: `Digit${digit}`,
      nativeCode: digit.charCodeAt(0),
      modifiers: shiftedDigit === -1 ? 0 : 8,
      unmodifiedText: digit
    };
  }
  const physical = punctuation.find(([plain2, shifted2]) => character === plain2 || character === shifted2);
  if (!physical) throw new Error("Unsupported physical key");
  const [plain, shifted, code, nativeCode] = physical;
  return { ...key, code, nativeCode, modifiers: character === shifted ? 8 : 0, unmodifiedText: plain };
}

// src/rhythm.ts
var ANSI_KEY_COORDS = {
  Backquote: [0, 0],
  Digit1: [1, 0],
  Digit2: [2, 0],
  Digit3: [3, 0],
  Digit4: [4, 0],
  Digit5: [5, 0],
  Digit6: [6, 0],
  Digit7: [7, 0],
  Digit8: [8, 0],
  Digit9: [9, 0],
  Digit0: [10, 0],
  Minus: [11, 0],
  Equal: [12, 0],
  Backspace: [13.5, 0],
  KeyQ: [1.5, 1],
  KeyW: [2.5, 1],
  KeyE: [3.5, 1],
  KeyR: [4.5, 1],
  KeyT: [5.5, 1],
  KeyY: [6.5, 1],
  KeyU: [7.5, 1],
  KeyI: [8.5, 1],
  KeyO: [9.5, 1],
  KeyP: [10.5, 1],
  BracketLeft: [11.5, 1],
  BracketRight: [12.5, 1],
  Backslash: [13.75, 1],
  KeyA: [1.75, 2],
  KeyS: [2.75, 2],
  KeyD: [3.75, 2],
  KeyF: [4.75, 2],
  KeyG: [5.75, 2],
  KeyH: [6.75, 2],
  KeyJ: [7.75, 2],
  KeyK: [8.75, 2],
  KeyL: [9.75, 2],
  Semicolon: [10.75, 2],
  Quote: [11.75, 2],
  Enter: [13.25, 2],
  KeyZ: [2.25, 3],
  KeyX: [3.25, 3],
  KeyC: [4.25, 3],
  KeyV: [5.25, 3],
  KeyB: [6.25, 3],
  KeyN: [7.25, 3],
  KeyM: [8.25, 3],
  Comma: [9.25, 3],
  Period: [10.25, 3],
  Slash: [11.25, 3],
  Space: [6.5, 4]
};
var ANSI_KEY_HAND = {
  Backquote: "left",
  Digit1: "left",
  Digit2: "left",
  Digit3: "left",
  Digit4: "left",
  Digit5: "left",
  KeyQ: "left",
  KeyW: "left",
  KeyE: "left",
  KeyR: "left",
  KeyT: "left",
  KeyA: "left",
  KeyS: "left",
  KeyD: "left",
  KeyF: "left",
  KeyG: "left",
  KeyZ: "left",
  KeyX: "left",
  KeyC: "left",
  KeyV: "left",
  KeyB: "left",
  Space: "thumb",
  Digit6: "right",
  Digit7: "right",
  Digit8: "right",
  Digit9: "right",
  Digit0: "right",
  Minus: "right",
  Equal: "right",
  Backspace: "right",
  KeyY: "right",
  KeyU: "right",
  KeyI: "right",
  KeyO: "right",
  KeyP: "right",
  BracketLeft: "right",
  BracketRight: "right",
  Backslash: "right",
  KeyH: "right",
  KeyJ: "right",
  KeyK: "right",
  KeyL: "right",
  Semicolon: "right",
  Quote: "right",
  Enter: "right",
  KeyN: "right",
  KeyM: "right",
  Comma: "right",
  Period: "right",
  Slash: "right"
};
function keyDistance(a, b) {
  if (!a || !b) return 0;
  const coordA = ANSI_KEY_COORDS[a];
  const coordB = ANSI_KEY_COORDS[b];
  if (!coordA || !coordB) return 0;
  return Math.hypot(coordA[0] - coordB[0], coordA[1] - coordB[1]);
}
function classifyWordPosition(step) {
  if (step.kind === "backspace") return "backspacing";
  if (step.kind === "enter") return "punctuation";
  if (step.character === " ") return "whitespace";
  if (step.before === "" || step.before.endsWith("\n")) return "paragraph-start";
  if (/[.!?;:]\s*$/.test(step.before)) return "after-punctuation";
  if (!/[a-zA-Z0-9]$/.test(step.before)) return "word-start";
  if (!/[a-zA-Z0-9]/.test(step.character)) return "punctuation";
  return "word-middle";
}
function extractKeystrokeFeatures(steps) {
  const specs = steps.map(keyParameters);
  const features = [];
  let consecutiveBackspaces = 0;
  for (let i = 0; i < steps.length; i++) {
    const step = steps[i];
    const spec = specs[i];
    const prevKeyCode = i > 0 ? specs[i - 1].code : null;
    const nextKeyCode = i + 1 < steps.length ? specs[i + 1].code : null;
    const hand = ANSI_KEY_HAND[spec.code] ?? "right";
    const prevHand = prevKeyCode ? ANSI_KEY_HAND[prevKeyCode] ?? "right" : null;
    if (step.kind === "backspace") consecutiveBackspaces++;
    else consecutiveBackspaces = 0;
    features.push({
      index: i,
      keyCode: spec.code,
      prevKeyCode,
      nextKeyCode,
      distanceFromPrev: keyDistance(prevKeyCode, spec.code),
      distanceToNext: keyDistance(spec.code, nextKeyCode),
      hand,
      prevHand,
      sameHandAsPrev: prevHand !== null && hand !== "thumb" && prevHand === hand,
      isShifted: (spec.modifiers & 8) !== 0,
      modifiers: spec.modifiers,
      wordPosition: classifyWordPosition(step),
      isTypo: step.source === "typo",
      isCognitivePause: step.pauseHint === "cognitive",
      consecutiveBackspaces
    });
  }
  return features;
}
var MODIFIER_GAP_MS = 6;
function enforceTimingConstraints(steps, timings) {
  if (timings.length !== steps.length) {
    throw new Error(`Timing length mismatch: expected ${steps.length}, got ${timings.length}`);
  }
  const specs = steps.map(keyParameters);
  const normalized = timings.map((timing) => ({
    ikiMs: Math.max(1, Math.round(Number.isFinite(timing.ikiMs) ? timing.ikiMs : 1)),
    dwellMs: Math.max(1, Math.round(Number.isFinite(timing.dwellMs) ? timing.dwellMs : 1))
  }));
  for (let i = 0; i < normalized.length - 1; i++) {
    const currSpec = specs[i];
    const nextSpec = specs[i + 1];
    const curr = normalized[i];
    const next = normalized[i + 1];
    if (currSpec.modifiers !== nextSpec.modifiers || currSpec.code === nextSpec.code) {
      if (next.ikiMs < MODIFIER_GAP_MS + 1) {
        next.ikiMs = MODIFIER_GAP_MS + 1;
      }
      curr.dwellMs = Math.max(1, Math.min(curr.dwellMs, next.ikiMs - MODIFIER_GAP_MS));
    }
  }
  return normalized;
}
function createRhythmRng(seed) {
  let state = (seed === void 0 ? Date.now() ^ Math.floor(Math.random() * 4294967296) : seed) >>> 0;
  return () => {
    state = state + 1831565813 >>> 0;
    let t = Math.imul(state ^ state >>> 15, 1 | state);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function sampleLogNormalFactor(rng, sigma) {
  const u1 = Math.max(1e-6, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.exp(Math.max(-1.2, Math.min(1.5, sigma * z)));
}
var HeuristicRhythmProvider = class {
  name = "heuristic";
  defaultSeed;
  defaultTargetWpm;
  constructor(options = {}) {
    this.defaultSeed = options.seed;
    this.defaultTargetWpm = options.targetWpm ?? 72;
  }
  async predictTimings(steps, options = {}) {
    const features = extractKeystrokeFeatures(steps);
    const rng = createRhythmRng(options.seed ?? this.defaultSeed);
    const targetWpm = Math.max(20, Math.min(160, options.targetWpm ?? this.defaultTargetWpm));
    const speedScale = 72 / targetWpm;
    const rawTimings = features.map((feat, i) => {
      const step = steps[i];
      const prevStep = i > 0 ? steps[i - 1] : void 0;
      let baseIki;
      let baseDwell;
      let sigma = 0.16;
      switch (feat.wordPosition) {
        case "backspacing": {
          if (feat.isCognitivePause) {
            baseIki = 920;
            baseDwell = 58;
            sigma = 0.22;
          } else if (feat.consecutiveBackspaces === 1) {
            baseIki = 365;
            baseDwell = 56;
            sigma = 0.14;
          } else if (feat.consecutiveBackspaces === 2) {
            baseIki = 165;
            baseDwell = 50;
            sigma = 0.1;
          } else if (feat.consecutiveBackspaces === 3) {
            baseIki = 122;
            baseDwell = 48;
            sigma = 0.08;
          } else {
            baseIki = 96;
            baseDwell = 46;
            sigma = 0.08;
          }
          break;
        }
        case "paragraph-start":
          baseIki = i === 0 ? 240 : 380;
          baseDwell = 96;
          sigma = 0.2;
          break;
        case "after-punctuation":
          baseIki = 310 + feat.distanceFromPrev * 6;
          baseDwell = 94;
          sigma = 0.22;
          break;
        case "punctuation":
          baseIki = step.kind === "enter" ? 280 : 145 + feat.distanceFromPrev * 5;
          baseDwell = 76;
          sigma = 0.18;
          break;
        case "whitespace":
          baseIki = 118 + feat.distanceFromPrev * 4;
          baseDwell = 82;
          sigma = 0.14;
          break;
        case "word-start":
          baseIki = 132 + feat.distanceFromPrev * 6;
          baseDwell = 95;
          sigma = 0.16;
          break;
        case "word-middle":
        default:
          if (feat.sameHandAsPrev) {
            baseIki = 112 + feat.distanceFromPrev * 14;
            baseDwell = 90;
          } else {
            baseIki = 78 + feat.distanceFromPrev * 4;
            baseDwell = 104;
          }
          break;
      }
      if (feat.isShifted && feat.wordPosition !== "backspacing") {
        baseIki += 42;
      }
      if (step.source === "typo-correction" && step.kind === "character" && prevStep?.kind === "backspace") {
        baseIki = Math.max(baseIki, 185);
      } else if (step.source === "draft-revision" && step.kind === "character" && prevStep?.kind === "backspace") {
        baseIki = Math.max(baseIki, 340);
      }
      const scaledIki = baseIki * (feat.isCognitivePause ? 1 : speedScale);
      const scaledDwell = baseDwell * Math.sqrt(speedScale);
      const ikiMs = Math.max(1, Math.round(scaledIki * sampleLogNormalFactor(rng, sigma)));
      const dwellMs = Math.max(1, Math.round(scaledDwell * sampleLogNormalFactor(rng, 0.1)));
      return { ikiMs, dwellMs };
    });
    return enforceTimingConstraints(steps, rawTimings);
  }
};

// scripts/eval-heuristic.mjs
var payload = JSON.parse(readFileSync(0, "utf8"));
var provider = new HeuristicRhythmProvider();
var results = [];
for (const item of payload.sequences) {
  const timings = await provider.predictTimings(item.steps, {
    seed: item.seed ?? 42,
    targetWpm: item.target_wpm ?? 60
  });
  results.push({
    iki_ms: timings.map((t) => t.ikiMs),
    dwell_ms: timings.map((t) => t.dwellMs)
  });
}
process.stdout.write(`${JSON.stringify({ results })}
`);
