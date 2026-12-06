import * as ort from 'onnxruntime-web/wasm';
import { compileModelSpec } from './rhythm-features.ts';
import type { CompiledModelSpec, ModelSpec } from './rhythm-features.ts';
import { OnnxRhythmCore } from './rhythm-onnx-core.ts';
import type { OnnxStepInput, OnnxStepOutput, OnnxStepRunner } from './rhythm-onnx-core.ts';
import type { WorkerAssetUrls, WorkerPredictRequest, WorkerPredictResponse } from './rhythm-offscreen.ts';

interface WorkerGlobalLike {
  addEventListener(type: 'message', listener: (event: MessageEvent<WorkerPredictRequest>) => void): void;
  postMessage(message: WorkerPredictResponse): void;
}

const workerScope = globalThis as unknown as WorkerGlobalLike;

class OrtWebStepRunner implements OnnxStepRunner {
  private readonly session: ort.InferenceSession;
  private readonly kvShape: readonly [number, number, number, number, number];
  private readonly maskShape: readonly [number, number, number, number];

  constructor(session: ort.InferenceSession, spec: CompiledModelSpec) {
    this.session = session;
    const cfg = spec.modelConfig;
    this.kvShape = [cfg.n_layers, 1, cfg.n_heads, cfg.infer_window, cfg.head_dim];
    this.maskShape = [1, 1, 1, cfg.infer_window + 1];
  }

  async runStep(input: OnnxStepInput): Promise<OnnxStepOutput> {
    const feeds: Record<string, ort.Tensor> = {
      cat_ids: new ort.Tensor('int64', input.catIds, [1, 12]),
      cont_feats: new ort.Tensor('float32', input.contFeats, [1, 28]),
      past_k: new ort.Tensor('float32', input.pastK, this.kvShape),
      past_v: new ort.Tensor('float32', input.pastV, this.kvShape),
      attn_mask: new ort.Tensor('float32', input.attnMask, this.maskShape),
    };
    const results = await this.session.run(feeds);
    const mdnTensor = results.mdn_params;
    const presentKTensor = results.present_k;
    const presentVTensor = results.present_v;
    if (!mdnTensor || !presentKTensor || !presentVTensor) {
      throw new Error('ONNX step output missing mdn_params/present_k/present_v');
    }
    return {
      mdnParams: mdnTensor.data as Float32Array,
      presentK: presentKTensor.data as Float32Array,
      presentV: presentVTensor.data as Float32Array,
    };
  }
}

interface CachedCore {
  readonly key: string;
  readonly core: OnnxRhythmCore;
  readonly loadMs: number;
}

let cachedPromise: Promise<CachedCore> | null = null;
let cachedKey: string | null = null;
let requestQueue: Promise<void> = Promise.resolve();

function assetCacheKey(assets: WorkerAssetUrls): string {
  return `${assets.modelUrl}|${assets.specUrl}|${assets.ortBaseUrl}`;
}

async function initCore(assets: WorkerAssetUrls): Promise<CachedCore> {
  const t0 = performance.now();
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = assets.ortBaseUrl;

  const [specResponse, modelResponse] = await Promise.all([
    fetch(assets.specUrl),
    fetch(assets.modelUrl),
  ]);
  if (!specResponse.ok) {
    throw new Error(`无法加载模型规格文件 (${specResponse.status})`);
  }
  if (!modelResponse.ok) {
    throw new Error(`无法加载 ONNX 模型 (${modelResponse.status})`);
  }

  const [rawSpec, modelBuffer] = await Promise.all([
    specResponse.json() as Promise<ModelSpec>,
    modelResponse.arrayBuffer(),
  ]);
  const spec = compileModelSpec(rawSpec);
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuffer), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const loadMs = Math.round((performance.now() - t0) * 10) / 10;
  return {
    key: assetCacheKey(assets),
    core: new OnnxRhythmCore(new OrtWebStepRunner(session, spec), spec),
    loadMs,
  };
}

async function getCore(assets: WorkerAssetUrls): Promise<{ core: OnnxRhythmCore; loadMs: number }> {
  const key = assetCacheKey(assets);
  if (cachedPromise && cachedKey === key) {
    const cached = await cachedPromise;
    return { core: cached.core, loadMs: 0 };
  }

  cachedKey = key;
  const initPromise = initCore(assets).catch((error) => {
    if (cachedPromise === initPromise) {
      cachedPromise = null;
      cachedKey = null;
    }
    throw error;
  });
  cachedPromise = initPromise;
  const cached = await initPromise;
  return { core: cached.core, loadMs: cached.loadMs };
}

async function handlePredict(request: WorkerPredictRequest): Promise<WorkerPredictResponse> {
  try {
    const { core, loadMs } = await getCore(request.assets);
    const t0 = performance.now();
    const timings = await core.predictTimings(request.steps, request.options);
    const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
    return {
      id: request.id,
      ok: true,
      timings,
      elapsedMs,
      loadMs,
    };
  } catch (error) {
    return {
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

workerScope.addEventListener('message', (event: MessageEvent<WorkerPredictRequest>) => {
  const request = event.data;
  if (!request || request.type !== 'predict') return;

  requestQueue = requestQueue.then(async () => {
    const response = await handlePredict(request);
    workerScope.postMessage(response);
  });
});
