// Depth model (Depth Anything V2 Small, Apache-2.0) in its own thread, so a slow frame never freezes the guide.
// in:  { type: "load" } | { type: "frame", bitmap }      out: { type: "ready", device } | { type: "depth", data, w, h, ms } | { type: "error", where, message }
import { AutoModel, Tensor, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

env.allowLocalModels = false;
const MODEL = "onnx-community/depth-anything-v2-small";
const SIDE = 252;   // shorter side in pixels, a multiple of 14 (the model's patch): small, because speed matters more than detail
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];   // what the model was trained with
let model = null;

async function load() {
  const tries = [];
  if (navigator.gpu && (await navigator.gpu.requestAdapter())) tries.push({ device: "webgpu", dtype: "q4f16" }, { device: "webgpu", dtype: "q4" });   // 19 MB / 27 MB
  tries.push({ device: "wasm", dtype: "q8" });
  let last;
  for (const opts of tries) {
    try {
      model = await AutoModel.from_pretrained(MODEL, opts);
      await run(new Uint8ClampedArray(SIDE * SIDE * 4), SIDE, SIDE);   // first run compiles; also proves it works here
      return opts.device + "/" + opts.dtype;
    } catch (e) { last = e; model = null; console.warn("Netra depth: " + opts.device + "/" + opts.dtype + " failed", e); }
  }
  throw last;
}
async function run(rgba, width, height) {
  const n = width * height, px = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) px[c * n + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  const { predicted_depth } = await model({ pixel_values: new Tensor("float32", px, [1, 3, height, width]) });
  const [h, w] = predicted_depth.dims.slice(-2);
  const data = Float32Array.from(predicted_depth.data);
  predicted_depth.dispose?.();
  return { data, w, h };
}
onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") return postMessage({ type: "ready", device: await load() });
    const t = performance.now();
    const k = SIDE / Math.min(msg.bitmap.width, msg.bitmap.height);
    const w = Math.round((msg.bitmap.width * k) / 14) * 14, h = Math.round((msg.bitmap.height * k) / 14) * 14;
    const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    ctx.drawImage(msg.bitmap, 0, 0, w, h);
    msg.bitmap.close();
    const out = await run(ctx.getImageData(0, 0, w, h).data, w, h);
    postMessage({ type: "depth", ...out, ms: Math.round(performance.now() - t) }, [out.data.buffer]);
  } catch (e) {
    postMessage({ type: "error", where: msg.type, message: String(e?.message || e) });
  }
};
