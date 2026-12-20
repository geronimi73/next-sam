import { createSAM2WebGPU } from "./sam2-webgpu";

const WEIGHTS_URL =
  process.env.NEXT_PUBLIC_SAM2_WEIGHTS_URL ||
  "https://huggingface.co/g-ronimo/sam2-tiny/resolve/main/sam2_hiera_tiny_fp16.bin";
const CACHE_DB = "next-sam-cache";
const CACHE_KEY = "sam2-hiera-tiny-fp16-v1";

function openCache() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(CACHE_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore("models");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function cacheGet(key) {
  try {
    const db = await openCache();
    return await new Promise((resolve) => {
      const req = db.transaction("models", "readonly").objectStore("models").get(key);
      req.onsuccess = () => { db.close(); resolve(req.result || null); };
      req.onerror = () => { db.close(); resolve(null); };
    });
  } catch {
    return null;
  }
}

async function cachePut(key, buf) {
  try {
    const db = await openCache();
    await new Promise((resolve) => {
      const tx = db.transaction("models", "readwrite");
      tx.objectStore("models").put(buf, key);
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); resolve(); };
    });
  } catch (e) {
    console.warn("IndexedDB cache write failed:", e);
  }
}

async function createSAM2Wasm(weightsBuf) {
  const resp = await fetch("/sam2.wasm");
  if (!resp.ok) throw new Error(`Failed to fetch /sam2.wasm (${resp.status})`);
  const { instance } = await WebAssembly.instantiate(await resp.arrayBuffer(), {
    env: { emscripten_notify_memory_growth() {} },
  });
  const ex = instance.exports;
  ex._initialize();

  const wPtr = ex.sam_malloc(weightsBuf.byteLength);
  if (!wPtr) throw new Error("WASM out of memory for weights");
  new Uint8Array(ex.memory.buffer, wPtr, weightsBuf.byteLength).set(new Uint8Array(weightsBuf));
  const rc = ex.sam_init(wPtr, weightsBuf.byteLength);
  ex.sam_free(wPtr);
  if (rc !== 0) throw new Error(`sam_init failed (${rc})`);

  return {
    info: { backend: "wasm", f16: false },
    async encode(imageF32) {
      const ptr = ex.sam_malloc(imageF32.byteLength);
      if (!ptr) throw new Error("WASM out of memory for image");
      new Float32Array(ex.memory.buffer, ptr, imageF32.length).set(imageF32);
      const r = ex.sam_encode(ptr);
      ex.sam_free(ptr);
      if (r !== 0) throw new Error(`sam_encode failed (${r})`);
    },
    async decode(points, maskInputF32) {
      const n = points.length;
      const cPtr = ex.sam_malloc(n * 8);
      const lPtr = ex.sam_malloc(n * 4);
      const mInPtr = maskInputF32 ? ex.sam_malloc(65536 * 4) : 0;
      const mOutPtr = ex.sam_malloc(3 * 65536 * 4);
      const iouPtr = ex.sam_malloc(12);
      try {
        const coords = new Float32Array(n * 2);
        const labels = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          coords[i * 2] = points[i].x;
          coords[i * 2 + 1] = points[i].y;
          labels[i] = points[i].label;
        }
        new Float32Array(ex.memory.buffer, cPtr, n * 2).set(coords);
        new Float32Array(ex.memory.buffer, lPtr, n).set(labels);
        if (maskInputF32) new Float32Array(ex.memory.buffer, mInPtr, 65536).set(maskInputF32);
        const r = ex.sam_decode(n, cPtr, lPtr, mInPtr, maskInputF32 ? 1 : 0, mOutPtr, iouPtr);
        if (r !== 0) throw new Error(`sam_decode failed (${r})`);
        const masks = new Float32Array(ex.memory.buffer, mOutPtr, 3 * 65536).slice();
        const iouPredictions = new Float32Array(ex.memory.buffer, iouPtr, 3).slice();
        return { masks, dims: [1, 3, 256, 256], iouPredictions };
      } finally {
        ex.sam_free(cPtr);
        ex.sam_free(lPtr);
        if (mInPtr) ex.sam_free(mInPtr);
        ex.sam_free(mOutPtr);
        ex.sam_free(iouPtr);
      }
    },
    destroy() {},
  };
}

export class SAM2 {
  weightsBuf = null;
  engine = null;

  async downloadModels() {
    let buf = await cacheGet(CACHE_KEY);
    if (buf && buf.byteLength > 0) {
      this.weightsBuf = buf;
      return;
    }
    const resp = await fetch(WEIGHTS_URL, { mode: "cors" });
    if (!resp.ok) throw new Error(`Failed to fetch weights (${resp.status})`);
    buf = await resp.arrayBuffer();
    this.weightsBuf = buf;
    await cachePut(CACHE_KEY, buf);
  }

  async createSessions(forceBackend) {
    if (!this.weightsBuf) return { success: false, device: null };

    if (forceBackend !== "wasm") {
      try {
        this.engine = await createSAM2WebGPU(this.weightsBuf);
        this.weightsBuf = null; // free 60 MB JS ArrayBuffer immediately
        return { success: true, device: this.engine.info.f16 ? "webgpu (f16)" : "webgpu (f32)" };
      } catch (e) {
        console.warn("WebGPU unavailable, falling back to WASM:", e);
      }
    }

    try {
      this.engine = await createSAM2Wasm(this.weightsBuf);
      this.weightsBuf = null; // free 60 MB JS ArrayBuffer immediately
      return { success: true, device: "wasm" };
    } catch (e) {
      console.error("WASM backend failed:", e);
      this.weightsBuf = null;
      return { success: false, device: null };
    }
  }

  async encodeImage(float32Array) {
    await this.engine.encode(float32Array);
  }

  async decode(points, maskArray) {
    return await this.engine.decode(points, maskArray || null);
  }
}
