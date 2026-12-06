import { OFFSCREEN_RHYTHM_TARGET } from './rhythm-offscreen.ts';
import type {
  OffscreenPredictRequest,
  OffscreenPredictResponse,
  WorkerPredictRequest,
  WorkerPredictResponse,
} from './rhythm-offscreen.ts';

interface PendingWorkerRequest {
  readonly resolve: (response: OffscreenPredictResponse) => void;
}

let worker: Worker | null = null;
let nextRequestId = 1;
const pending = new Map<number, PendingWorkerRequest>();

function failAllPending(reason: string) {
  for (const entry of pending.values()) {
    entry.resolve({ ok: false, error: reason });
  }
  pending.clear();
  if (worker) {
    worker.terminate();
    worker = null;
  }
}

function getWorker(): Worker {
  if (worker) return worker;
  const instance = new Worker(chrome.runtime.getURL('rhythm-worker.js'), { type: 'module' });
  instance.addEventListener('message', (event: MessageEvent<WorkerPredictResponse>) => {
    const response = event.data;
    if (!response || typeof response.id !== 'number') return;
    const entry = pending.get(response.id);
    if (!entry) return;
    pending.delete(response.id);
    if (response.ok) {
      entry.resolve({
        ok: true,
        timings: response.timings,
        elapsedMs: response.elapsedMs,
        loadMs: response.loadMs,
      });
    } else {
      entry.resolve({ ok: false, error: response.error });
    }
  });
  instance.addEventListener('error', (event: ErrorEvent) => {
    failAllPending(event.message || 'ONNX Worker 运行异常');
  });
  instance.addEventListener('messageerror', () => {
    failAllPending('ONNX Worker 消息序列化失败');
  });
  worker = instance;
  return instance;
}

function runInWorker(request: OffscreenPredictRequest): Promise<OffscreenPredictResponse> {
  return new Promise((resolve) => {
    const id = nextRequestId++;
    pending.set(id, { resolve });
    try {
      const payload: WorkerPredictRequest = {
        id,
        type: 'predict',
        steps: request.steps,
        options: request.options,
        assets: {
          modelUrl: chrome.runtime.getURL('models/rhythm-1m.onnx'),
          specUrl: chrome.runtime.getURL('models/model_spec.json'),
          ortBaseUrl: chrome.runtime.getURL('ort/'),
        },
      };
      getWorker().postMessage(payload);
    } catch (error) {
      pending.delete(id);
      resolve({ ok: false, error: error instanceof Error ? error.message : String(error) });
    }
  });
}

chrome.runtime.onMessage.addListener((request: unknown, sender, sendResponse) => {
  const msg = request as Partial<OffscreenPredictRequest> | undefined;
  if (sender.id !== chrome.runtime.id || msg?.target !== OFFSCREEN_RHYTHM_TARGET) {
    return;
  }
  if (msg.action !== 'predict' || !Array.isArray(msg.steps)) {
    sendResponse({ ok: false, error: '无效的 Offscreen 推理请求' } satisfies OffscreenPredictResponse);
    return;
  }
  void runInWorker(msg as OffscreenPredictRequest).then(
    (response) => sendResponse(response),
    (error) => sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) }),
  );
  return true;
});
