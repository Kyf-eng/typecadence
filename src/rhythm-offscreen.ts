import { enforceTimingConstraints, HeuristicRhythmProvider } from './rhythm.ts';
import type { RhythmPredictOptions, RhythmProvider, StepTiming } from './rhythm.ts';
import type { Step } from './trajectory.ts';

export const OFFSCREEN_DOCUMENT_PATH = 'offscreen.html';
export const OFFSCREEN_RHYTHM_TARGET = 'offscreen-rhythm';
export const DEFAULT_OFFSCREEN_TIMEOUT_MS = 10_000;

export interface OffscreenPredictRequest {
  readonly target: typeof OFFSCREEN_RHYTHM_TARGET;
  readonly action: 'predict';
  readonly steps: readonly Step[];
  readonly options?: RhythmPredictOptions;
}

export type OffscreenPredictResponse =
  | {
      readonly ok: true;
      readonly timings: StepTiming[];
      readonly elapsedMs: number;
      readonly loadMs: number;
    }
  | {
      readonly ok: false;
      readonly error: string;
    };

export interface WorkerAssetUrls {
  readonly modelUrl: string;
  readonly specUrl: string;
  readonly ortBaseUrl: string;
}

export interface WorkerPredictRequest {
  readonly id: number;
  readonly type: 'predict';
  readonly steps: readonly Step[];
  readonly options?: RhythmPredictOptions;
  readonly assets: WorkerAssetUrls;
}

export type WorkerPredictResponse =
  | {
      readonly id: number;
      readonly ok: true;
      readonly timings: StepTiming[];
      readonly elapsedMs: number;
      readonly loadMs: number;
    }
  | {
      readonly id: number;
      readonly ok: false;
      readonly error: string;
    };

export interface RhythmExecutionStatus {
  readonly requested: 'onnx';
  readonly active: 'onnx' | 'heuristic';
  readonly elapsedMs: number | null;
  readonly loadMs: number | null;
  readonly fallbackReason: string | null;
}

export interface OffscreenOnnxRhythmProviderOptions {
  readonly defaultOptions?: RhythmPredictOptions;
  readonly timeoutMs?: number;
  readonly fallback?: RhythmProvider;
  readonly onStatus?: (status: RhythmExecutionStatus) => void;
  readonly ensureDocument?: () => Promise<void>;
  readonly sendRequest?: (request: OffscreenPredictRequest) => Promise<OffscreenPredictResponse>;
}

let creatingDocument: Promise<void> | null = null;

export async function ensureOffscreenDocument(): Promise<void> {
  if (typeof chrome === 'undefined' || !chrome.runtime?.getURL) {
    throw new Error('chrome.runtime 不可用');
  }
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH);
  if (typeof chrome.runtime.getContexts === 'function') {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [offscreenUrl],
    });
    if (contexts.length > 0) return;
  }

  if (!chrome.offscreen?.createDocument) {
    throw new Error('chrome.offscreen API 不可用');
  }

  if (creatingDocument) {
    await creatingDocument;
    return;
  }

  creatingDocument = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_DOCUMENT_PATH,
      reasons: ['WORKERS'],
      justification: 'Run local ONNX typing rhythm inference in a dedicated Web Worker.',
    })
    .catch((error: unknown) => {
      const message = error instanceof Error ? error.message : String(error);
      if (!/only a single offscreen document/i.test(message)) {
        throw error;
      }
    })
    .finally(() => {
      creatingDocument = null;
    });

  await creatingDocument;
}

async function sendOffscreenRequest(request: OffscreenPredictRequest): Promise<OffscreenPredictResponse> {
  try {
    return (await chrome.runtime.sendMessage(request)) as OffscreenPredictResponse;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/receiving end does not exist|could not establish connection/i.test(message)) {
      await new Promise((resolve) => setTimeout(resolve, 100));
      return (await chrome.runtime.sendMessage(request)) as OffscreenPredictResponse;
    }
    throw error;
  }
}

class OffscreenTimeoutError extends Error {
  constructor(timeoutMs: number) {
    super(`ONNX 推理超时（>${timeoutMs}ms）`);
    this.name = 'OffscreenTimeoutError';
  }
}

function formatFallbackReason(error: unknown): string {
  if (error instanceof OffscreenTimeoutError) {
    return `${error.message}，已自动降级为规则引擎`;
  }
  const raw = error instanceof Error ? error.message : String(error);
  const compact = raw.replace(/\s+/g, ' ').trim();
  const short = compact.length > 120 ? `${compact.slice(0, 117)}...` : compact;
  return `ONNX 推理不可用（${short || '未知错误'}），已自动降级为规则引擎`;
}

function validateTimings(timings: unknown, expectedLength: number): timings is StepTiming[] {
  if (!Array.isArray(timings) || timings.length !== expectedLength) {
    return false;
  }
  for (const item of timings) {
    if (
      typeof item !== 'object' ||
      item === null ||
      typeof item.ikiMs !== 'number' ||
      !Number.isFinite(item.ikiMs) ||
      item.ikiMs <= 0 ||
      typeof item.dwellMs !== 'number' ||
      !Number.isFinite(item.dwellMs) ||
      item.dwellMs <= 0
    ) {
      return false;
    }
  }
  return true;
}

export class OffscreenOnnxRhythmProvider implements RhythmProvider {
  readonly name = 'onnx-offscreen';
  private readonly defaultOptions: RhythmPredictOptions;
  private readonly timeoutMs: number;
  private readonly fallback: RhythmProvider;
  private readonly onStatus?: (status: RhythmExecutionStatus) => void;
  private readonly ensureDoc: () => Promise<void>;
  private readonly sendReq: (request: OffscreenPredictRequest) => Promise<OffscreenPredictResponse>;

  constructor(options: OffscreenOnnxRhythmProviderOptions = {}) {
    this.defaultOptions = options.defaultOptions ?? {};
    this.timeoutMs = Math.max(1, options.timeoutMs ?? DEFAULT_OFFSCREEN_TIMEOUT_MS);
    this.fallback = options.fallback ?? new HeuristicRhythmProvider(this.defaultOptions);
    this.onStatus = options.onStatus;
    this.ensureDoc = options.ensureDocument ?? ensureOffscreenDocument;
    this.sendReq = options.sendRequest ?? sendOffscreenRequest;
  }

  async predictTimings(steps: readonly Step[], options: RhythmPredictOptions = {}): Promise<StepTiming[]> {
    if (steps.length === 0) return [];

    const mergedOptions: RhythmPredictOptions = { ...this.defaultOptions, ...options };
    const request: OffscreenPredictRequest = {
      target: OFFSCREEN_RHYTHM_TARGET,
      action: 'predict',
      steps,
      options: mergedOptions,
    };

    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const workPromise = this.ensureDoc().then(() => this.sendReq(request));
      void workPromise.catch(() => undefined);
      const timeoutPromise = new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new OffscreenTimeoutError(this.timeoutMs)), this.timeoutMs);
      });
      const response = await Promise.race([workPromise, timeoutPromise]);

      if (!response || response.ok !== true) {
        const errMsg = response && response.ok === false ? response.error : 'Offscreen 未返回推理结果';
        throw new Error(errMsg || 'Offscreen 推理失败');
      }
      if (!validateTimings(response.timings, steps.length)) {
        throw new Error('ONNX 返回的节奏数组长度或数值无效');
      }

      const constrained = enforceTimingConstraints(steps, response.timings);
      this.onStatus?.({
        requested: 'onnx',
        active: 'onnx',
        elapsedMs: Number.isFinite(response.elapsedMs) ? response.elapsedMs : null,
        loadMs: Number.isFinite(response.loadMs) ? response.loadMs : null,
        fallbackReason: null,
      });
      return constrained;
    } catch (error) {
      const fallbackReason = formatFallbackReason(error);
      this.onStatus?.({
        requested: 'onnx',
        active: 'heuristic',
        elapsedMs: null,
        loadMs: null,
        fallbackReason,
      });
      return this.fallback.predictTimings(steps, mergedOptions);
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    }
  }
}
