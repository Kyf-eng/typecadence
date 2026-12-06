import { readFile } from 'node:fs/promises';
import * as ort from 'onnxruntime-node';
import type { RhythmPredictOptions, RhythmProvider, StepTiming } from './rhythm.ts';
import { compileModelSpec } from './rhythm-features.ts';
import type { CompiledModelSpec, ModelSpec } from './rhythm-features.ts';
import { OnnxRhythmCore } from './rhythm-onnx-core.ts';
import type { OnnxStepInput, OnnxStepOutput, OnnxStepRunner } from './rhythm-onnx-core.ts';
import type { Step } from './trajectory.ts';

class OrtNodeStepRunner implements OnnxStepRunner {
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

export interface CreateNodeOnnxOptions {
  readonly modelPath: string;
  readonly specPath?: string;
  readonly defaultOptions?: RhythmPredictOptions;
}

export class NodeOnnxRhythmProvider implements RhythmProvider {
  readonly name = 'onnx-node';
  private readonly session: ort.InferenceSession;
  private readonly core: OnnxRhythmCore;

  constructor(
    session: ort.InferenceSession,
    spec: CompiledModelSpec,
    defaultOptions: RhythmPredictOptions = {},
  ) {
    this.session = session;
    this.core = new OnnxRhythmCore(new OrtNodeStepRunner(session, spec), spec, defaultOptions);
  }

  static async create(options: CreateNodeOnnxOptions): Promise<NodeOnnxRhythmProvider> {
    const specUrl = options.specPath
      ? options.specPath
      : new URL('../models/model_spec.json', import.meta.url);
    const rawSpec = JSON.parse(await readFile(specUrl, 'utf8')) as ModelSpec;
    const spec = compileModelSpec(rawSpec);
    const session = await ort.InferenceSession.create(options.modelPath, {
      executionProviders: ['cpu'],
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
    });
    return new NodeOnnxRhythmProvider(session, spec, options.defaultOptions);
  }

  async predictTimings(steps: readonly Step[], options?: RhythmPredictOptions): Promise<StepTiming[]> {
    return this.core.predictTimings(steps, options);
  }

  async dispose(): Promise<void> {
    await this.session.release();
  }
}

export async function createNodeOnnxRhythmProvider(
  options: CreateNodeOnnxOptions,
): Promise<NodeOnnxRhythmProvider> {
  return NodeOnnxRhythmProvider.create(options);
}
