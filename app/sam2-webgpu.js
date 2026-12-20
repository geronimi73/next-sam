// SAM2 Hiera-Tiny as WebGPU compute shaders 
// Weights: flat binary from scripts/export_sam2.py (fp16 weights + fp32 biases/norms/embeds).

const MAGIC = 0x324d4153; // "SAM2"
const BLOCK_DIMS = [96, 96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768];
const BLOCK_OUT_DIMS = [96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768, 768];
const BLOCK_HEADS = [1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 8, 8];
const BLOCK_WINDOWS = [8, 8, 4, 4, 14, 14, 14, 14, 14, 14, 14, 7];
const BLOCK_HW = [256, 256, 128, 128, 64, 64, 64, 64, 64, 64, 64, 32];
const Q_POOL = new Set([1, 3, 10]);
const GLOBAL_ATT = new Set([5, 7, 9]);
const FPN_DIMS = [768, 384, 192, 96];

const EPI_NONE = 0;
const EPI_GELU = 1;
const EPI_RELU = 2;
const EPI_RES = 3;

const BM = 64;
const BN = 64;
const BK = 16;
const TM = 4;
const TN = 8;
const TX = BN / TN; // 8
const TY = BM / TM; // 16
const NT = TX * TY; // 128

// Mirrors export_bin() in scripts/export_sam2.py
function layoutWeights() {
  let wf = 0; // f16 index
  let bf = 0; // f32 index
  const W = (n, k) => {
    const o = { off: wf, n, k };
    wf += n * k;
    return o;
  };
  const B = (n) => {
    const o = bf;
    bf += n;
    return o;
  };

  // --- FP16 weights ---
  const patchW = wf; wf += 96 * 3 * 7 * 7;
  const blocks = [];
  for (let i = 0; i < 12; i++) {
    const dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
    const blk = {};
    if (Q_POOL.has(i)) blk.projW = W(dOut, dIn);
    blk.qkvW = W(3 * dOut, dIn);
    blk.attnProjW = W(dOut, dOut);
    blk.mlp0W = W(4 * dOut, dOut);
    blk.mlp1W = W(dOut, 4 * dOut);
    blocks.push(blk);
  }
  const neckW = FPN_DIMS.map((c) => W(256, c));
  const convS0W = W(32, 256);
  const convS1W = W(64, 256);

  const maskD0W = wf; wf += 4 * 1 * 2 * 2;
  const maskD3W = wf; wf += 16 * 4 * 2 * 2;
  const maskD6W = W(256, 16);

  const twBlocks = [];
  for (let i = 0; i < 2; i++) {
    twBlocks.push({
      saQ: W(256, 256), saK: W(256, 256), saV: W(256, 256), saO: W(256, 256),
      t2iQ: W(128, 256), t2iK: W(128, 256), t2iV: W(128, 256), t2iO: W(256, 128),
      mlp0: W(2048, 256), mlp1: W(256, 2048),
      i2tQ: W(128, 256), i2tK: W(128, 256), i2tV: W(128, 256), i2tO: W(256, 128),
    });
  }
  const finT2i = { q: W(128, 256), k: W(128, 256), v: W(128, 256), o: W(256, 128) };
  const dc1W = W(256, 256); // [4*64, 256]
  const dc2W = W(128, 64);  // [4*32, 64]
  const hyperW = [0, 1, 2, 3].map(() => [W(256, 256), W(256, 256), W(32, 256)]);
  const iouW = [W(256, 256), W(256, 256), W(4, 256)];

  // --- FP32 biases, norms, embeddings ---
  const patchB = B(96);
  for (let i = 0; i < 12; i++) {
    const dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
    const blk = blocks[i];
    blk.norm1W = B(dIn); blk.norm1B = B(dIn);
    if (Q_POOL.has(i)) blk.projB = B(dOut);
    blk.qkvB = B(3 * dOut);
    blk.attnProjB = B(dOut);
    blk.norm2W = B(dOut); blk.norm2B = B(dOut);
    blk.mlp0B = B(4 * dOut);
    blk.mlp1B = B(dOut);
  }
  const neckB = FPN_DIMS.map(() => B(256));
  const convS0B = B(32);
  const convS1B = B(64);
  const posEmbed = B(96 * 7 * 7);
  const posEmbedWin = B(96 * 8 * 8);
  const noMemEmbed = B(256);

  const maskD0B = B(4), maskD1W = B(4), maskD1B = B(4);
  const maskD3B = B(16), maskD4W = B(16), maskD4B = B(16);
  const maskD6B = B(256);
  for (let i = 0; i < 2; i++) {
    const t = twBlocks[i];
    t.saQB = B(256); t.saKB = B(256); t.saVB = B(256); t.saOB = B(256);
    t.n1W = B(256); t.n1B = B(256);
    t.t2iQB = B(128); t.t2iKB = B(128); t.t2iVB = B(128); t.t2iOB = B(256);
    t.n2W = B(256); t.n2B = B(256);
    t.mlp0B = B(2048); t.mlp1B = B(256);
    t.n3W = B(256); t.n3B = B(256);
    t.n4W = B(256); t.n4B = B(256);
    t.i2tQB = B(128); t.i2tKB = B(128); t.i2tVB = B(128); t.i2tOB = B(256);
  }
  finT2i.qB = B(128); finT2i.kB = B(128); finT2i.vB = B(128); finT2i.oB = B(256);
  const normFinalW = B(256), normFinalB = B(256);
  const dc1B = B(64), dc1LnW = B(64), dc1LnB = B(64), dc2B = B(32);
  const hyperB = [0, 1, 2, 3].map(() => [B(256), B(256), B(32)]);
  const iouB = [B(256), B(256), B(4)];
  const gauss = B(2 * 128);
  const ptEmbeds = [0, 1, 2, 3].map(() => B(256));
  const notAPt = B(256);
  const noMask = B(256);
  const objScoreTok = B(256);
  const iouTok = B(256);
  const maskToks = B(4 * 256);

  return {
    patchW, patchB, blocks, neckW, neckB, convS0W, convS0B, convS1W, convS1B,
    posEmbed, posEmbedWin, noMemEmbed,
    maskD0W, maskD0B, maskD1W, maskD1B, maskD3W, maskD3B, maskD4W, maskD4B, maskD6W, maskD6B,
    twBlocks, finT2i, normFinalW, normFinalB, dc1W, dc1B, dc1LnW, dc1LnB, dc2W, dc2B,
    hyperW, hyperB, iouW, iouB, gauss, ptEmbeds, notAPt, noMask, objScoreTok, iouTok, maskToks,
    f16Total: wf, f32Total: bf,
  };
}

// Keys cubic (a = -0.75) matching PyTorch F.interpolate(mode='bicubic', align_corners=False)
function cubicWeight(x) {
  const a = -0.75;
  const ax = Math.abs(x);
  if (ax <= 1) return ((a + 2) * ax - (a + 3)) * ax * ax + 1;
  if (ax < 2) return ((a * ax - 5 * a) * ax + 8 * a) * ax - 4 * a;
  return 0;
}

function buildPosEmbed(f32, posOff, winOff) {
  const C = 96, S0 = 7, S1 = 256;
  const tmp = new Float32Array(C * S0 * S1);
  // 1D weights for 7 -> 256
  const idx = new Int32Array(S1 * 4);
  const wts = new Float32Array(S1 * 4);
  for (let i = 0; i < S1; i++) {
    const src = (i + 0.5) * (S0 / S1) - 0.5;
    const base = Math.floor(src);
    const t = src - base;
    let sum = 0;
    for (let k = 0; k < 4; k++) {
      idx[i * 4 + k] = Math.min(S0 - 1, Math.max(0, base - 1 + k));
      const w = cubicWeight(t - (-1 + k));
      wts[i * 4 + k] = w;
      sum += w;
    }
    const inv = 1 / sum;
    for (let k = 0; k < 4; k++) wts[i * 4 + k] *= inv;
  }
  // Horizontal pass
  for (let c = 0; c < C; c++) {
    const cOff = posOff + c * S0 * S0;
    for (let y = 0; y < S0; y++) {
      for (let x = 0; x < S1; x++) {
        let s = 0;
        const xb = x * 4;
        for (let k = 0; k < 4; k++) s += f32[cOff + y * S0 + idx[xb + k]] * wts[xb + k];
        tmp[(c * S0 + y) * S1 + x] = s;
      }
    }
  }
  // Vertical pass + add tiled 8x8 window pos embed -> channel-last [256*256, 96]
  const out = new Float32Array(S1 * S1 * C);
  for (let y = 0; y < S1; y++) {
    const yb = y * 4;
    const wy = y & 7;
    for (let x = 0; x < S1; x++) {
      const wx = x & 7;
      const oBase = (y * S1 + x) * C;
      for (let c = 0; c < C; c++) {
        let s = 0;
        const cOff = c * S0 * S1;
        for (let k = 0; k < 4; k++) s += tmp[cOff + idx[yb + k] * S1 + x] * wts[yb + k];
        out[oBase + c] = s + f32[winOff + (c * 8 + wy) * 8 + wx];
      }
    }
  }
  return out;
}

function buildDensePE(f32, gaussOff) {
  const S = 64, HALF = 128, TWO_PI = 2 * Math.PI;
  const out = new Float32Array(S * S * 256);
  for (let y = 0; y < S; y++) {
    const yn = 2 * ((y + 0.5) / S) - 1;
    for (let x = 0; x < S; x++) {
      const xn = 2 * ((x + 0.5) / S) - 1;
      const o = (y * S + x) * 256;
      for (let j = 0; j < HALF; j++) {
        const a = (xn * f32[gaussOff + j] + yn * f32[gaussOff + HALF + j]) * TWO_PI;
        out[o + j] = Math.sin(a);
        out[o + HALF + j] = Math.cos(a);
      }
    }
  }
  return out;
}

function buildPromptTokens(f32, L, points) {
  const P = points.length;
  const S = 6 + P + 1; // obj_score(1) + iou(1) + mask(4) + points(P) + pad(1)
  const out = new Float32Array(S * 256);
  out.set(f32.subarray(L.objScoreTok, L.objScoreTok + 256), 0);
  out.set(f32.subarray(L.iouTok, L.iouTok + 256), 256);
  out.set(f32.subarray(L.maskToks, L.maskToks + 1024), 512);
  const TWO_PI = 2 * Math.PI;
  for (let i = 0; i <= P; i++) {
    const isPad = i === P;
    const o = (6 + i) * 256;
    if (isPad) {
      out.set(f32.subarray(L.notAPt, L.notAPt + 256), o);
    } else {
      const px = (points[i].x + 0.5) / 1024;
      const py = (points[i].y + 0.5) / 1024;
      const xn = 2 * px - 1;
      const yn = 2 * py - 1;
      const peOff = L.ptEmbeds[points[i].label] ?? L.ptEmbeds[0];
      for (let j = 0; j < 128; j++) {
        const a = (xn * f32[L.gauss + j] + yn * f32[L.gauss + 128 + j]) * TWO_PI;
        out[o + j] = Math.sin(a) + f32[peOff + j];
        out[o + 128 + j] = Math.cos(a) + f32[peOff + 128 + j];
      }
    }
  }
  return { tokens: out, S };
}

function f32ToF16Array(src) {
  const dst = new Uint16Array(src.length);
  const dv = new DataView(new ArrayBuffer(4));
  for (let i = 0; i < src.length; i++) {
    dv.setFloat32(0, src[i], true);
    const x = dv.getUint32(0, true);
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = x & 0x7fffff;
    if (exp <= 0) {
      if (exp < -10) { dst[i] = sign; continue; }
      mant = (mant | 0x800000) >>> (1 - exp);
      dst[i] = sign | ((mant + 0x1000) >>> 13);
    } else if (exp >= 31) {
      dst[i] = sign | 0x7c00;
    } else {
      dst[i] = sign | (exp << 10) | ((mant + 0x1000) >>> 13);
    }
  }
  return dst;
}

// ── WGSL Shaders ─────────────────────────────────────────────────────────────

const GELU_WGSL = `
fn gelu_fn(x: f32) -> f32 {
  let s = x * 0.7071067811865476;
  let ax = abs(s);
  var e = 1.0;
  if (ax < 5.0) {
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    e = y;
  }
  if (s < 0.0) { e = -e; }
  return 0.5 * x * (1.0 + e);
}`;

function packWeightsShader() {
  // Packs row-major fp16 [N, K] into [nTile, kTile, kk, n4] vec4<f16>
  return /* wgsl */`enable f16;
struct PP { N: u32, K: u32, srcOff: u32, dstOff: u32, kTiles: u32, nTiles: u32, total: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f16>>;
@group(0) @binding(2) var<uniform> p: PP;

fn rd(n: u32, k: u32) -> f16 {
  if (n >= p.N || k >= p.K) { return 0.0h; }
  let idx = p.srcOff + n * p.K + k;
  let pair = unpack2x16float(src[idx >> 1u]);
  if ((idx & 1u) == 0u) { return f16(pair.x); }
  return f16(pair.y);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= p.total) { return; }
  let n4 = i % 16u;
  let t1 = i / 16u;
  let kk = t1 % 16u;
  let t2 = t1 / 16u;
  let kt = t2 % p.kTiles;
  let nt = t2 / p.kTiles;
  let k = kt * 16u + kk;
  let n0 = nt * 64u + n4 * 4u;
  dst[p.dstOff + i] = vec4<f16>(rd(n0, k), rd(n0 + 1u, k), rd(n0 + 2u, k), rd(n0 + 3u, k));
}`;
}

function gemmShader(f16, epi) {
  const T = f16 ? "f16" : "f32";
  const BV = TN / 4; // 2 vec4s per thread
  const accVar = (i, j) => (f16 ? `s${i}_${j}` : `c${i}_${j}`);
  const decl = [], step = [], flush = [], stores = [];
  for (let i = 0; i < TM; i++) for (let j = 0; j < BV; j++) {
    decl.push(`var c${i}_${j} = vec4<f32>(0.0);`);
    if (f16) {
      step.push(`var s${i}_${j} = vec4<f16>(0.0h);`);
      flush.push(`c${i}_${j} += vec4<f32>(s${i}_${j});`);
    }
  }
  for (let kk = 0; kk < BK; kk++) {
    for (let i = 0; i < TM; i++) step.push(`let a${kk}_${i} = As[(ty * ${TM}u + ${i}u) * ${BK}u + ${kk}u];`);
    for (let j = 0; j < BV; j++) step.push(`let b${kk}_${j} = Bs[${kk * (BN / 4)}u + tx * ${BV}u + ${j}u];`);
    for (let i = 0; i < TM; i++) for (let j = 0; j < BV; j++) {
      step.push(`${accVar(i, j)} += a${kk}_${i} * b${kk}_${j};`);
    }
  }
  for (let i = 0; i < TM; i++) for (let j = 0; j < BV; j++) for (let e = 0; e < 4; e++) {
    stores.push(`st(m0 + ty * ${TM}u + ${i}u, n0 + tx * ${TN}u + ${j * 4 + e}u, c${i}_${j}[${e}]);`);
  }
  const epiCode =
    epi === EPI_GELU ? "v = gelu_fn(v);" :
    epi === EPI_RELU ? "v = max(v, 0.0);" :
    epi === EPI_RES ? "v = v + f32(aux[p.auxOff + m * p.N + n]);" : "";

  const loadBs = f16 ? `
    let wBase = p.wOff + (wg.x * p.kTiles + kt) * ${(BK * BN) / 4}u;
    for (var it = li; it < ${(BK * BN) / 4}u; it += ${NT}u) {
      Bs[it] = wts[wBase + it];
    }` : `
    for (var it = li; it < ${(BK * BN) / 4}u; it += ${NT}u) {
      let kk = it / ${BN / 4}u;
      let n4 = it % ${BN / 4}u;
      let k = k0 + kk;
      var q = vec4<f32>(0.0);
      if (k < p.K) {
        let nb = n0 + n4 * 4u;
        for (var e = 0u; e < 4u; e++) {
          let nn = nb + e;
          if (nn < p.N) {
            let idx = p.wOff + nn * p.K + k;
            let pr = unpack2x16float(wts[idx >> 1u]);
            q[e] = select(pr.y, pr.x, (idx & 1u) == 0u);
          }
        }
      }
      Bs[it] = q;
    }`;

  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct GP { M: u32, N: u32, K: u32, kTiles: u32, aOff: u32, wOff: u32, bOff: u32, cOff: u32, auxOff: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> src: array<${T}>;
@group(0) @binding(1) var<storage, read> wts: array<${f16 ? "vec4<f16>" : "u32"}>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<${T}>;
@group(0) @binding(4) var<storage, read> aux: array<${T}>;
@group(0) @binding(5) var<uniform> p: GP;

var<workgroup> As: array<${T}, ${BM * BK}>;
var<workgroup> Bs: array<vec4<${T}>, ${(BK * BN) / 4}>;
${epi === EPI_GELU ? GELU_WGSL : ""}

fn st(m: u32, n: u32, acc: f32) {
  if (m >= p.M || n >= p.N) { return; }
  var v = acc + bias[p.bOff + n];
  ${epiCode}
  dst[p.cOff + m * p.N + n] = ${T}(v);
}

@compute @workgroup_size(${NT}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let tx = li % ${TX}u;
  let ty = li / ${TX}u;
  let n0 = wg.x * ${BN}u;
  let m0 = wg.y * ${BM}u;
  ${decl.join("\n  ")}
  for (var kt = 0u; kt < p.kTiles; kt++) {
    let k0 = kt * ${BK}u;
    for (var it = li; it < ${BM * BK}u; it += ${NT}u) {
      let mm = it / ${BK}u;
      let kk = it % ${BK}u;
      let gm = m0 + mm;
      let gk = k0 + kk;
      As[it] = select(${T}(0.0), src[p.aOff + gm * p.K + gk], gm < p.M && gk < p.K);
    }${loadBs}
    workgroupBarrier();
    {
      ${step.join("\n      ")}
      ${flush.join("\n      ")}
    }
    workgroupBarrier();
  }
  ${stores.join("\n  ")}
}`;
}

function flashAttnShader(f16, hd, bq) {
  const T = f16 ? "f16" : "f32";
  const BK_A = hd <= 32 ? 32 : 16;
  const HD4 = hd / 4;
  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct AP {
  Nq: u32, Nkv: u32, heads: u32, qStride: u32,
  kStride: u32, vStride: u32, qOff: u32, kOff: u32,
  vOff: u32, outOff: u32, outStride: u32, _p: u32,
};
@group(0) @binding(0) var<storage, read> qBuf: array<${T}>;
@group(0) @binding(1) var<storage, read> kBuf: array<${T}>;
@group(0) @binding(2) var<storage, read> vBuf: array<${T}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${T}>;
@group(0) @binding(4) var<uniform> p: AP;

const HD: u32 = ${hd}u;
const HD4: u32 = ${HD4}u;
const BQA: u32 = ${bq}u;
const BKA: u32 = ${BK_A}u;
const SCALE: f32 = ${1.0 / Math.sqrt(hd)};

var<workgroup> Ks: array<vec4<${T}>, ${BK_A * HD4}>;
var<workgroup> Vs: array<vec4<${T}>, ${BK_A * HD4}>;

@compute @workgroup_size(${bq}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let qIdx = wg.x * BQA + li;
  let h = wg.y;
  let win = wg.z;
  let hOff = h * HD;
  let valid = qIdx < p.Nq;

  var qVec: array<vec4<${T}>, ${HD4}>;
  var acc: array<vec4<f32>, ${HD4}>;
  let qBase = p.qOff + (win * p.Nq + qIdx) * p.qStride + hOff;
  for (var d = 0u; d < HD4; d++) {
    acc[d] = vec4<f32>(0.0);
    if (valid) {
      let o = qBase + d * 4u;
      qVec[d] = vec4<${T}>(qBuf[o], qBuf[o + 1u], qBuf[o + 2u], qBuf[o + 3u]);
    } else {
      qVec[d] = vec4<${T}>(0.0);
    }
  }
  var m = -1e30;
  var l = 0.0;
  var scores: array<f32, ${BK_A}>;

  let kvBase = win * p.Nkv;
  for (var k0 = 0u; k0 < p.Nkv; k0 += BKA) {
    for (var it = li; it < BKA * HD4; it += BQA) {
      let kk = it / HD4;
      let d = (it % HD4) * 4u;
      let gk = k0 + kk;
      if (gk < p.Nkv) {
        let kvRow = kvBase + gk;
        let ko = p.kOff + kvRow * p.kStride + hOff + d;
        let vo = p.vOff + kvRow * p.vStride + hOff + d;
        Ks[it] = vec4<${T}>(kBuf[ko], kBuf[ko + 1u], kBuf[ko + 2u], kBuf[ko + 3u]);
        Vs[it] = vec4<${T}>(vBuf[vo], vBuf[vo + 1u], vBuf[vo + 2u], vBuf[vo + 3u]);
      } else {
        Ks[it] = vec4<${T}>(0.0);
        Vs[it] = vec4<${T}>(0.0);
      }
    }
    workgroupBarrier();
    if (valid) {
      let kEnd = min(BKA, p.Nkv - k0);
      var mTile = -1e30;
      for (var kk = 0u; kk < kEnd; kk++) {
        var dotv = 0.0;
        let kb = kk * HD4;
        for (var d = 0u; d < HD4; d++) {
          dotv += dot(vec4<f32>(qVec[d]), vec4<f32>(Ks[kb + d]));
        }
        let s = dotv * SCALE;
        scores[kk] = s;
        mTile = max(mTile, s);
      }
      let mn = max(m, mTile);
      let alpha = exp(m - mn);
      l *= alpha;
      for (var d = 0u; d < HD4; d++) { acc[d] *= alpha; }
      for (var kk = 0u; kk < kEnd; kk++) {
        let w = exp(scores[kk] - mn);
        l += w;
        let kb = kk * HD4;
        for (var d = 0u; d < HD4; d++) {
          acc[d] += w * vec4<f32>(Vs[kb + d]);
        }
      }
      m = mn;
    }
    workgroupBarrier();
  }
  if (valid) {
    let inv = 1.0 / l;
    let oBase = p.outOff + (win * p.Nq + qIdx) * p.outStride + hOff;
    for (var d = 0u; d < HD4; d++) {
      let v = acc[d] * inv;
      let o = oBase + d * 4u;
      outBuf[o] = ${T}(v.x);
      outBuf[o + 1u] = ${T}(v.y);
      outBuf[o + 2u] = ${T}(v.z);
      outBuf[o + 3u] = ${T}(v.w);
    }
  }
}`;
}

function layerNormShader(f16) {
  const T = f16 ? "f16" : "f32";
  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct LP { M: u32, C: u32, inOff: u32, outOff: u32, wOff: u32, bOff: u32, eps: f32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<${T}>;
@group(0) @binding(1) var<storage, read> f32p: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<${T}>;
@group(0) @binding(3) var<uniform> p: LP;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.y * 1024u + wg.x;
  if (row >= p.M) { return; }
  let rb = p.inOff + row * p.C;
  var s = 0.0;
  for (var c = li; c < p.C; c += 64u) { s += f32(src[rb + c]); }
  smem[li] = s;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (li < stride) { smem[li] += smem[li + stride]; }
    workgroupBarrier();
  }
  let mean = smem[0] / f32(p.C);
  var vr = 0.0;
  for (var c = li; c < p.C; c += 64u) {
    let d = f32(src[rb + c]) - mean;
    vr += d * d;
  }
  smem[li] = vr;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (li < stride) { smem[li] += smem[li + stride]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(smem[0] / f32(p.C) + p.eps);
  let ob = p.outOff + row * p.C;
  for (var c = li; c < p.C; c += 64u) {
    let v = (f32(src[rb + c]) - mean) * inv * f32p[p.wOff + c] + f32p[p.bOff + c];
    dst[ob + c] = ${T}(v);
  }
}`;
}

function patchEmbedShader(f16) {
  const T = f16 ? "f16" : "f32";
  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct PP { wOff: u32, bOff: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> img: array<f32>; // [3, 1024, 1024]
@group(0) @binding(1) var<storage, read> wts: array<u32>; // fp16 [96, 3, 7, 7]
@group(0) @binding(2) var<storage, read> f32p: array<f32>;
@group(0) @binding(3) var<storage, read> posEmbed: array<f32>; // [256*256, 96]
@group(0) @binding(4) var<storage, read_write> dst: array<${T}>; // [256*256, 96]
@group(0) @binding(5) var<uniform> p: PP;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let pix = g.x;
  if (pix >= 65536u) { return; }
  let oy = pix / 256u;
  let ox = pix % 256u;
  let oBase = pix * 96u;
  for (var oc = 0u; oc < 96u; oc++) {
    var acc = f32p[p.bOff + oc] + posEmbed[oBase + oc];
    let wOc = p.wOff + oc * 147u;
    for (var ic = 0u; ic < 3u; ic++) {
      let imgC = ic * 1048576u;
      let wIc = wOc + ic * 49u;
      for (var ky = 0u; ky < 7u; ky++) {
        let iy = i32(oy * 4u + ky) - 3;
        if (iy < 0 || iy >= 1024) { continue; }
        let rowOff = imgC + u32(iy) * 1024u;
        for (var kx = 0u; kx < 7u; kx++) {
          let ix = i32(ox * 4u + kx) - 3;
          if (ix < 0 || ix >= 1024) { continue; }
          let wi = wIc + ky * 7u + kx;
          let pr = unpack2x16float(wts[wi >> 1u]);
          let wv = select(pr.y, pr.x, (wi & 1u) == 0u);
          acc += img[rowOff + u32(ix)] * wv;
        }
      }
    }
    dst[oBase + oc] = ${T}(acc);
  }
}`;
}

function miscOpsShader(f16) {
  const T = f16 ? "f16" : "f32";
  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct MP {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  p8: u32, p9: u32, p10: u32, p11: u32,
};
@group(0) @binding(0) var<storage, read> a: array<${T}>;
@group(0) @binding(1) var<storage, read> b: array<${T}>;
@group(0) @binding(2) var<storage, read> f32p: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<${T}>;
@group(0) @binding(4) var<uniform> p: MP;
${GELU_WGSL}

// 1) Window partition: [H, W, C] -> [nWy*nWx*win*win, C] with zero-pad
// p0=H, p1=W, p2=C, p3=win, p4=nWx, p5=inOff, p6=outOff
@compute @workgroup_size(128, 1, 1)
fn win_part(@builtin(global_invocation_id) g: vec3<u32>) {
  let H = p.p0; let W = p.p1; let C = p.p2; let win = p.p3; let nWx = p.p4;
  let total = ((H + win - 1u) / win) * win * nWx * win * C;
  let i = g.x;
  if (i >= total) { return; }
  let c = i % C;
  let pix = i / C;
  let ww = win * win;
  let wp = pix % ww;
  let wIdx = pix / ww;
  let wy = wIdx / nWx;
  let wx = wIdx % nWx;
  let y = wy * win + wp / win;
  let x = wx * win + wp % win;
  dst[p.p6 + i] = select(${T}(0.0), a[p.p5 + (y * W + x) * C + c], y < H && x < W);
}

// 2) Window unpartition: [nWy*nWx*win*win, C] -> [H, W, C] (crops pad)
// p0=H, p1=W, p2=C, p3=win, p4=nWx, p5=inOff, p6=outOff
@compute @workgroup_size(128, 1, 1)
fn win_unpart(@builtin(global_invocation_id) g: vec3<u32>) {
  let H = p.p0; let W = p.p1; let C = p.p2; let win = p.p3; let nWx = p.p4;
  let total = H * W * C;
  let i = g.x;
  if (i >= total) { return; }
  let c = i % C;
  let pix = i / C;
  let y = pix / W;
  let x = pix % W;
  let wIdx = (y / win) * nWx + (x / win);
  let wp = (y % win) * win + (x % win);
  dst[p.p6 + i] = a[p.p5 + (wIdx * win * win + wp) * C + c];
}

// 3) MaxPool 2x2 stride 2 on [nBatch, win, win, C] (stride/offset generalized for Q-pool & shortcut)
// p0=nBatch, p1=H, p2=W, p3=C, p4=inStride, p5=inOff, p6=outOff
@compute @workgroup_size(128, 1, 1)
fn maxpool2(@builtin(global_invocation_id) g: vec3<u32>) {
  let nB = p.p0; let H = p.p1; let W = p.p2; let C = p.p3;
  let oH = H / 2u; let oW = W / 2u;
  let total = nB * oH * oW * C;
  let i = g.x;
  if (i >= total) { return; }
  let c = i % C;
  let t1 = i / C;
  let ox = t1 % oW;
  let t2 = t1 / oW;
  let oy = t2 % oH;
  let bi = t2 / oH;
  let base = p.p5 + ((bi * H + oy * 2u) * W + ox * 2u) * p.p4 + c;
  let r1 = p.p4;
  let r2 = W * p.p4;
  let v0 = f32(a[base]);
  let v1 = f32(a[base + r1]);
  let v2 = f32(a[base + r2]);
  let v3 = f32(a[base + r2 + r1]);
  dst[p.p6 + i] = ${T}(max(max(v0, v1), max(v2, v3)));
}

// 4) Elementwise add: dst[i] = a[p2+i] + b[p3+i] (p0=count)
//    If p1==1: broadcast b over p4 (e.g., no_mem_embed)
//    If p1==2: nearest 2x upsample b from [p4, p5, C] (p6=C) added to a
@compute @workgroup_size(128, 1, 1)
fn add_op(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= p.p0) { return; }
  let av = f32(a[p.p2 + i]);
  var bv = 0.0;
  if (p.p1 == 0u) {
    bv = f32(b[p.p3 + i]);
  } else if (p.p1 == 1u) {
    bv = f32p[p.p3 + (i % p.p4)];
  } else {
    let C = p.p6;
    let c = i % C;
    let pix = i / C;
    let W = p.p5 * 2u;
    let uy = (pix / W) / 2u;
    let ux = (pix % W) / 2u;
    bv = f32(b[p.p3 + (uy * p.p5 + ux) * C + c]);
  }
  dst[p.p7 + i] = ${T}(av + bv);
}

// 5) 2x2 pixel-shuffle scatter + bias + add aux (for ConvTranspose2d 2x2 s2)
// Input a: [H*W, 4*C] where col = (ky*2 + kx)*C + c. Output: [2H*2W, C].
// p0=H, p1=W, p2=C, p3=bOff, p4=auxOff, p5=doGelu, p6=inOff, p7=outOff
@compute @workgroup_size(128, 1, 1)
fn shuffle2x2(@builtin(global_invocation_id) g: vec3<u32>) {
  let H = p.p0; let W = p.p1; let C = p.p2;
  let oH = H * 2u; let oW = W * 2u;
  let total = oH * oW * C;
  let i = g.x;
  if (i >= total) { return; }
  let c = i % C;
  let pix = i / C;
  let oy = pix / oW;
  let ox = pix % oW;
  let iy = oy / 2u; let ky = oy & 1u;
  let ix = ox / 2u; let kx = ox & 1u;
  var v = f32(a[p.p6 + (iy * W + ix) * (4u * C) + (ky * 2u + kx) * C + c])
        + f32p[p.p3 + c]
        + f32(b[p.p4 + i]);
  if (p.p5 == 1u) { v = gelu_fn(v); }
  dst[p.p7 + i] = ${T}(v);
}

// 6) Final decoder mask dot product: [3, 32] (from hyper_in[1..3]) x [65536, 32]^T -> [3, 65536] clamped [-32, 32]
// a = hyper_in (rows 1..3), b = feat [65536, 32]
@compute @workgroup_size(128, 1, 1)
fn mask_dot(@builtin(global_invocation_id) g: vec3<u32>) {
  let pix = g.x;
  if (pix >= 65536u) { return; }
  let mIdx = wg_or_p(g.y);
  var s = 0.0;
  let hb = p.p0 + (mIdx + 1u) * 32u;
  let fb = p.p1 + pix * 32u;
  for (var c = 0u; c < 32u; c++) { s += f32(a[hb + c]) * f32(b[fb + c]); }
  dst[p.p2 + mIdx * 65536u + pix] = ${T}(clamp(s, -32.0, 32.0));
}
fn wg_or_p(y: u32) -> u32 { return y; }

// 7) Mask downscaling 2x2 stride 2 conv: a [H, W, cin] -> dst [H/2, W/2, cout]
// f32p holds unpacked weights at p4? Better: read from b (fp16-cast weights stored as T) at p4!
// p0=H, p1=W, p2=cin, p3=cout, p4=wOff, p5=bOff, p6=inOff, p7=outOff
@compute @workgroup_size(64, 1, 1)
fn conv2x2s2(@builtin(global_invocation_id) g: vec3<u32>) {
  let oH = p.p0 / 2u; let oW = p.p1 / 2u; let cin = p.p2; let cout = p.p3;
  let total = oH * oW * cout;
  let i = g.x;
  if (i >= total) { return; }
  let oc = i % cout;
  let pix = i / cout;
  let oy = pix / oW;
  let ox = pix % oW;
  var acc = f32p[p.p5 + oc];
  let wBase = p.p4 + oc * cin * 4u;
  for (var ic = 0u; ic < cin; ic++) {
    for (var ky = 0u; ky < 2u; ky++) {
      for (var kx = 0u; kx < 2u; kx++) {
        let iv = f32(a[p.p6 + ((oy * 2u + ky) * p.p1 + (ox * 2u + kx)) * cin + ic]);
        let wv = f32p[wBase + ic * 4u + ky * 2u + kx];
        acc += iv * wv;
      }
    }
  }
  dst[p.p7 + i] = ${T}(acc);
}

// 8) Channel-last GELU in-place/copy: p0=count, p1=inOff, p2=outOff
@compute @workgroup_size(128, 1, 1)
fn gelu_op(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= p.p0) { return; }
  dst[p.p2 + i] = ${T}(gelu_fn(f32(a[p.p1 + i])));
}

// 9) Convert f32 -> T or T -> f32 handled by separate tiny copy/cast shader
`;
}

function castShader(f16, toF32) {
  const T = f16 ? "f16" : "f32";
  const srcT = toF32 ? T : "f32";
  const dstT = toF32 ? "f32" : T;
  return /* wgsl */`${f16 ? "enable f16;" : ""}
struct CP { n: u32, srcOff: u32, dstOff: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> src: array<${srcT}>;
@group(0) @binding(1) var<storage, read_write> dst: array<${dstT}>;
@group(0) @binding(2) var<uniform> p: CP;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.n) { return; }
  dst[p.dstOff + g.x] = ${dstT}(src[p.srcOff + g.x]);
}`;
}

export async function createSAM2WebGPU(weightsBuf) {
  if (!navigator?.gpu) throw new Error("WebGPU not available");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter");
  const f16 = adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: f16 ? ["shader-f16"] : [],
  });
  let deviceLostErr = null;
  let destroying = false;
  const onDeviceLost = device.lost.then((info) => {
    if (destroying) return new Promise(() => {});
    deviceLostErr = new Error(`GPU device lost: ${info.message || info.reason || "unknown"}`);
    deviceLostErr.deviceLost = true;
    throw deviceLostErr;
  });
  onDeviceLost.catch(() => {});
  const waitDone = () => {
    if (deviceLostErr) throw deviceLostErr;
    return Promise.race([device.queue.onSubmittedWorkDone(), onDeviceLost]);
  };

  const dv = new DataView(weightsBuf);
  if (dv.getUint32(0, true) !== MAGIC) throw new Error("Invalid SAM2 weights magic");
  const f16Count = dv.getUint32(8, true);
  const f32Count = dv.getUint32(12, true);
  const L = layoutWeights();
  const f16U16 = new Uint16Array(weightsBuf, 16, f16Count);
  const f32Arr = new Float32Array(weightsBuf, 16 + f16Count * 2, f32Count);
  const elemBytes = f16 ? 2 : 4;

  const mkBuf = (size, usage) =>
    device.createBuffer({ size: Math.max(16, (size + 15) & ~15), usage });
  const S_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const S_RO = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

  // Upload raw f16 weights (u32 words) & tiny patch-embed copy so rawWtsBuf can be freed after packing on f16
  let rawWtsBuf = mkBuf(f16U16.byteLength, S_RO);
  device.queue.writeBuffer(rawWtsBuf, 0, f16U16);
  const patchWtsBytes = 96 * 3 * 7 * 7 * 2;
  const patchWtsBuf = mkBuf(patchWtsBytes, S_RO);
  device.queue.writeBuffer(patchWtsBuf, 0, new Uint16Array(weightsBuf, 16, 96 * 3 * 7 * 7));
  const f32Buf = mkBuf(f32Arr.byteLength, S_RO);
  device.queue.writeBuffer(f32Buf, 0, f32Arr);
  const zeroBiasBuf = mkBuf(4096 * 4, S_RO); // zero-initialized by WebGPU spec

  // Build pos_embed & dense_pe on CPU once
  const posEmbedBuf = mkBuf(256 * 256 * 96 * 4, S_RO);
  device.queue.writeBuffer(posEmbedBuf, 0, buildPosEmbed(f32Arr, L.posEmbed, L.posEmbedWin));
  const densePEData = buildDensePE(f32Arr, L.gauss);
  const densePEBuf = mkBuf(densePEData.length * elemBytes, S_RO);
  device.queue.writeBuffer(densePEBuf, 0, f16 ? f32ToF16Array(densePEData) : densePEData);

  // Small mask_downscaling conv2x2 weights + biases unpacked to f32 (only 292 floats!)
  const unpackF16Slice = (off, n) => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const h = f16U16[off + i];
      const s = (h & 0x8000) ? -1 : 1;
      const e = (h >> 10) & 31;
      const m = h & 1023;
      if (e === 0) out[i] = s * Math.pow(2, -14) * (m / 1024);
      else if (e === 31) out[i] = s * Infinity;
      else out[i] = s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    return out;
  };
  const maskAll = new Float32Array(16 + 256 + 4 + 16);
  maskAll.set(unpackF16Slice(L.maskD0W, 16), 0);
  maskAll.set(unpackF16Slice(L.maskD3W, 256), 16);
  maskAll.set(f32Arr.subarray(L.maskD0B, L.maskD0B + 4), 272);
  maskAll.set(f32Arr.subarray(L.maskD3B, L.maskD3B + 16), 276);
  const maskConvWBuf = mkBuf(maskAll.byteLength, S_RO);
  device.queue.writeBuffer(maskConvWBuf, 0, maskAll);

  // Uniform ring buffer — write all uniforms for a command batch into ONE buffer with dynamic?
  // Simpler & guaranteed portable: a pool of small uniform buffers recycled per encode/decode.
  const uboPool = [];
  let uboIdx = 0;
  const getUBO = (u32Data) => {
    if (uboIdx >= uboPool.length) {
      uboPool.push(mkBuf(64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    }
    const buf = uboPool[uboIdx++];
    device.queue.writeBuffer(buf, 0, u32Data);
    return buf;
  };

  // Pipelines
  const mkPipe = (code, entry = "main") =>
    device.createComputePipeline({
      layout: "auto",
      compute: { module: device.createShaderModule({ code }), entryPoint: entry },
    });

  const gemmBGL = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const gemmLayout = device.createPipelineLayout({ bindGroupLayouts: [gemmBGL] });
  const gemmPipes = [EPI_NONE, EPI_GELU, EPI_RELU, EPI_RES].map((epi) =>
    device.createComputePipeline({
      layout: gemmLayout,
      compute: { module: device.createShaderModule({ code: gemmShader(f16, epi) }), entryPoint: "main" },
    })
  );
  const attnPipes = {
    96: { 16: mkPipe(flashAttnShader(f16, 96, 16)), 64: mkPipe(flashAttnShader(f16, 96, 64)) },
    32: { 16: mkPipe(flashAttnShader(f16, 32, 16)), 64: mkPipe(flashAttnShader(f16, 32, 64)) },
    16: { 16: mkPipe(flashAttnShader(f16, 16, 16)), 64: mkPipe(flashAttnShader(f16, 16, 64)) },
  };
  const lnPipe = mkPipe(layerNormShader(f16));
  const patchPipe = mkPipe(patchEmbedShader(f16));
  const miscBGL = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
    ],
  });
  const miscLayout = device.createPipelineLayout({ bindGroupLayouts: [miscBGL] });
  const miscMod = device.createShaderModule({ code: miscOpsShader(f16) });
  const miscPipe = (entry) =>
    device.createComputePipeline({ layout: miscLayout, compute: { module: miscMod, entryPoint: entry } });
  const winPartPipe = miscPipe("win_part");
  const winUnpartPipe = miscPipe("win_unpart");
  const maxpoolPipe = miscPipe("maxpool2");
  const addPipe = miscPipe("add_op");
  const shufflePipe = miscPipe("shuffle2x2");
  const maskDotPipe = miscPipe("mask_dot");
  const conv2x2Pipe = miscPipe("conv2x2s2");
  const geluPipe = miscPipe("gelu_op");
  const castToFPipe = f16 ? mkPipe(castShader(true, true)) : null;
  const castFromFPipe = f16 ? mkPipe(castShader(true, false)) : null;

  // Pack all GEMM weights for f16 path
  let packedWtsBuf = rawWtsBuf;
  const packedMeta = new Map(); // weightObj -> { off (vec4), kTiles }
  if (f16) {
    const packPipe = mkPipe(packWeightsShader());
    const allW = [];
    for (const b of L.blocks) {
      if (b.projW) allW.push(b.projW);
      allW.push(b.qkvW, b.attnProjW, b.mlp0W, b.mlp1W);
    }
    allW.push(...L.neckW, L.convS0W, L.convS1W, L.maskD6W);
    for (const t of L.twBlocks) {
      allW.push(
        t.saQ, t.saK, t.saV, t.saO,
        t.t2iQ, t.t2iK, t.t2iV, t.t2iO,
        t.mlp0, t.mlp1,
        t.i2tQ, t.i2tK, t.i2tV, t.i2tO
      );
    }
    allW.push(L.finT2i.q, L.finT2i.k, L.finT2i.v, L.finT2i.o, L.dc1W, L.dc2W);
    for (const h of L.hyperW) allW.push(...h);
    allW.push(...L.iouW);

    let totalVec4 = 0;
    for (const w of allW) {
      const kTiles = Math.ceil(w.k / BK);
      const nTiles = Math.ceil(w.n / BN);
      const vec4s = nTiles * kTiles * (BK * BN) / 4;
      packedMeta.set(w, { off: totalVec4, kTiles, nTiles, vec4s });
      totalVec4 += vec4s;
    }
    packedWtsBuf = mkBuf(totalVec4 * 8, S_RO); // vec4<f16> = 8 bytes
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(packPipe);
    for (const w of allW) {
      const m = packedMeta.get(w);
      const ubo = getUBO(new Uint32Array([w.n, w.k, w.off, m.off, m.kTiles, m.nTiles, m.vec4s, 0]));
      pass.setBindGroup(0, device.createBindGroup({
        layout: packPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rawWtsBuf } },
          { binding: 1, resource: { buffer: packedWtsBuf } },
          { binding: 2, resource: { buffer: ubo } },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(m.vec4s / 128));
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    await waitDone();
    rawWtsBuf.destroy();
    rawWtsBuf = null;
    uboIdx = 0;
  }

  // Pre-allocated scratch buffers (zero per-run allocations!)
  // b1 is always chunked into 2 halves so MAX_ELEMS = 65536*384 (50 MB f16 / 100 MB f32 < 128 MB default limit)
  const MAX_ELEMS = 65536 * 384;
  const imgBuf = mkBuf(3 * 1024 * 1024 * 4, S_RO);
  const xBuf = mkBuf(65536 * 96 * elemBytes, S_RW);     // main residual stream ping-pong A
  const xBuf2 = mkBuf(65536 * 96 * elemBytes, S_RW);    // main residual stream ping-pong B
  const normBuf = mkBuf(65536 * 96 * elemBytes, S_RW);  // also holds stage outputs / tmp
  const tmpA = mkBuf(MAX_ELEMS * elemBytes, S_RW);      // qkv / mlp / fpn[0]
  const tmpB = mkBuf(65536 * 96 * elemBytes, S_RW);     // attn out / win_part / dc1 LN
  const dummyBuf = mkBuf(64, S_RO);
  const qPoolBuf = mkBuf(16384 * 192 * elemBytes, S_RW);

  // Stage outputs (FPN inputs) & GPU-resident encoder outputs
  const stgBufs = [
    mkBuf(256 * 256 * 96 * elemBytes, S_RW),
    mkBuf(128 * 128 * 192 * elemBytes, S_RW),
    mkBuf(64 * 64 * 384 * elemBytes, S_RW),
    mkBuf(32 * 32 * 768 * elemBytes, S_RW),
  ];
  const fpnBufs = [
    null, // fpn[0] reuses tmpA
    mkBuf(128 * 128 * 256 * elemBytes, S_RW),
    mkBuf(64 * 64 * 256 * elemBytes, S_RW),
    mkBuf(32 * 32 * 256 * elemBytes, S_RW),
  ];
  const hr0Buf = mkBuf(256 * 256 * 32 * elemBytes, S_RW);
  const hr1Buf = mkBuf(128 * 128 * 64 * elemBytes, S_RW);
  const embBuf = mkBuf(64 * 64 * 256 * elemBytes, S_RW);

  // Decoder buffers
  const MAX_TOK = 64;
  const decTokBuf = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decQBuf = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decQBuf2 = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decTmpQ = mkBuf(MAX_TOK * 2048 * elemBytes, S_RW);
  const decTmpQ2 = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decQProj = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decKProj = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decVProj = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decAttnO = mkBuf(MAX_TOK * 256 * elemBytes, S_RW);
  const decSrcBuf = mkBuf(4096 * 256 * elemBytes, S_RW);
  const decKeysBuf = mkBuf(4096 * 256 * elemBytes, S_RW);
  const decKpeBuf = mkBuf(4096 * 256 * elemBytes, S_RW);
  const decImgQ = mkBuf(4096 * 128 * elemBytes, S_RW);
  const decImgK = mkBuf(4096 * 128 * elemBytes, S_RW);
  const decImgV = mkBuf(4096 * 128 * elemBytes, S_RW);
  const decImgAO = mkBuf(4096 * 128 * elemBytes, S_RW);
  const decUp1 = mkBuf(64 * 64 * 256 * elemBytes, S_RW);
  const decUp1Out = mkBuf(128 * 128 * 64 * elemBytes, S_RW);
  const decUp2 = mkBuf(128 * 128 * 128 * elemBytes, S_RW);
  const decUp2Out = mkBuf(256 * 256 * 32 * elemBytes, S_RW);
  const decHyper = mkBuf(4 * 32 * elemBytes, S_RW);
  const decHyperT = mkBuf(256 * elemBytes, S_RW);
  const decIou = mkBuf(4 * elemBytes, S_RW);
  const decIouT = mkBuf(256 * elemBytes, S_RW);
  const decMaskInF32 = mkBuf(256 * 256 * 4, S_RO);
  const decMaskInT = mkBuf(256 * 256 * elemBytes, S_RW);
  const decMaskOutT = mkBuf(3 * 256 * 256 * elemBytes, S_RW);
  const decMaskOutF32 = mkBuf(3 * 256 * 256 * 4, S_RW);
  const decIouOutF32 = mkBuf(4 * 4, S_RW);
  const readMaskBuf = mkBuf(3 * 256 * 256 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const readIouBuf = mkBuf(16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

  // Dispatch helpers
  const dispGemm = (pass, M, wObj, bOff, srcBuf, dstBuf, epi = EPI_NONE, auxBuf = dummyBuf, aOff = 0, cOff = 0, auxOff = 0) => {
    const N = wObj.n, K = wObj.k;
    const pm = f16 ? packedMeta.get(wObj) : null;
    const kTiles = pm ? pm.kTiles : Math.ceil(K / BK);
    const wOff = pm ? pm.off : wObj.off;
    const pipe = gemmPipes[epi];
    const useZero = bOff < 0;
    const ubo = getUBO(new Uint32Array([M, N, K, kTiles, aOff, wOff, useZero ? 0 : bOff, cOff, auxOff, 0, 0, 0]));
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: packedWtsBuf } },
        { binding: 2, resource: { buffer: useZero ? zeroBiasBuf : f32Buf } },
        { binding: 3, resource: { buffer: dstBuf } },
        { binding: 4, resource: { buffer: auxBuf } },
        { binding: 5, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(N / BN), Math.ceil(M / BM));
  };

  const epsScratch = new Float32Array(1);
  const epsU32 = new Uint32Array(epsScratch.buffer);
  const dispLN = (pass, M, C, wOff, bOff, srcBuf, dstBuf, eps = 1e-6, inOff = 0, outOff = 0) => {
    epsScratch[0] = eps;
    const ubo = getUBO(new Uint32Array([M, C, inOff, outOff, wOff, bOff, epsU32[0], 0]));
    pass.setPipeline(lnPipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: lnPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: f32Buf } },
        { binding: 2, resource: { buffer: dstBuf } },
        { binding: 3, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(Math.min(M, 1024), Math.ceil(M / 1024));
  };

  const dispAttn = (pass, hd, Nq, Nkv, heads, numWin, qBuf, kBuf, vBuf, outBuf, qStride, kStride, vStride, qOff, kOff, vOff, outOff, outStride) => {
    const bq = Nq <= 16 ? 16 : 64;
    const pipe = attnPipes[hd][bq];
    const ubo = getUBO(new Uint32Array([Nq, Nkv, heads, qStride, kStride, vStride, qOff, kOff, vOff, outOff, outStride, 0]));
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: qBuf } },
        { binding: 1, resource: { buffer: kBuf } },
        { binding: 2, resource: { buffer: vBuf } },
        { binding: 3, resource: { buffer: outBuf } },
        { binding: 4, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(Nq / bq), heads, numWin);
  };

  const dispMisc = (pass, pipe, wgCount, aBuf, bBuf, dstBuf, params, wgY = 1) => {
    const ubo = getUBO(new Uint32Array(params.length < 12 ? [...params, ...new Array(12 - params.length).fill(0)] : params));
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: aBuf } },
        { binding: 1, resource: { buffer: bBuf } },
        { binding: 2, resource: { buffer: f32Buf } },
        { binding: 3, resource: { buffer: dstBuf } },
        { binding: 4, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(wgCount, wgY);
  };

  const dispCast = (pass, pipe, n, srcBuf, dstBuf) => {
    const ubo = getUBO(new Uint32Array([n, 0, 0, 0]));
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: dstBuf } },
        { binding: 2, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(n / 256));
  };

  const dispConv2x2 = (pass, H, W, cin, cout, wOff, bOff, srcBuf, dstBuf) => {
    const oH = H / 2, oW = W / 2;
    const ubo = getUBO(new Uint32Array([H, W, cin, cout, wOff, bOff, 0, 0, 0, 0, 0, 0]));
    pass.setPipeline(conv2x2Pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: conv2x2Pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: dummyBuf } },
        { binding: 2, resource: { buffer: maskConvWBuf } },
        { binding: 3, resource: { buffer: dstBuf } },
        { binding: 4, resource: { buffer: ubo } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil((oH * oW * cout) / 64));
  };

  async function encode(imageF32) {
    if (deviceLostErr) throw deviceLostErr;
    uboIdx = 0;
    device.queue.writeBuffer(imgBuf, 0, imageF32);
    let enc = device.createCommandEncoder();
    let pass = enc.beginComputePass();

    const flush = async () => {
      pass.end();
      device.queue.submit([enc.finish()]);
      await waitDone();
      uboIdx = 0;
      enc = device.createCommandEncoder();
      pass = enc.beginComputePass();
    };

    // 1. Patch embed + pos_embed -> xBuf [65536, 96]
    {
      const ubo = getUBO(new Uint32Array([L.patchW, L.patchB, 0, 0]));
      pass.setPipeline(patchPipe);
      pass.setBindGroup(0, device.createBindGroup({
        layout: patchPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: imgBuf } },
          { binding: 1, resource: { buffer: patchWtsBuf } },
          { binding: 2, resource: { buffer: f32Buf } },
          { binding: 3, resource: { buffer: posEmbedBuf } },
          { binding: 4, resource: { buffer: xBuf } },
          { binding: 5, resource: { buffer: ubo } },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(65536 / 64));
    }

    const stageEnds = new Map([[0, 0], [2, 1], [9, 2], [11, 3]]);
    let curX = xBuf, othX = xBuf2;
    const swapX = () => { const t = curX; curX = othX; othX = t; };

    for (let i = 0; i < 12; i++) {
      const blk = L.blocks[i];
      const dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
      const heads = BLOCK_HEADS[i];
      const win = BLOCK_WINDOWS[i];
      const H = BLOCK_HW[i], W = H;
      const isPool = Q_POOL.has(i);
      const isGlobal = GLOBAL_ATT.has(i);
      const oH = isPool ? H / 2 : H, oW = isPool ? W / 2 : W;
      const M = H * W, oM = oH * oW;

      dispLN(pass, M, dIn, blk.norm1W, blk.norm1B, curX, normBuf, 1e-6);
      if (isPool) {
        dispGemm(pass, M, blk.projW, blk.projB, normBuf, tmpA);
        dispMisc(pass, maxpoolPipe, Math.ceil((oM * dOut) / 128), tmpA, dummyBuf, othX,
          [1, H, W, dOut, dOut, 0, 0]);
      }

      if (isGlobal) {
        dispGemm(pass, M, blk.qkvW, blk.qkvB, normBuf, tmpA);
        dispAttn(pass, 96, M, M, heads, 1, tmpA, tmpA, tmpA, tmpB, 3 * dOut, 3 * dOut, 3 * dOut, 0, dOut, 2 * dOut, 0, dOut);
        dispGemm(pass, M, blk.attnProjW, blk.attnProjB, tmpB, othX, EPI_RES, curX);
        swapX();
      } else {
        const nWy = Math.ceil(H / win), nWx = Math.ceil(W / win);
        const numWin = nWy * nWx;
        const winM = numWin * win * win;
        const outWin = isPool ? win / 2 : win;
        const outWinM = numWin * outWin * outWin;

        if (i === 1) {
          const halfWin = numWin / 2;
          const halfIn = halfWin * win * win;
          const halfOut = halfWin * outWin * outWin;
          for (let h = 0; h < 2; h++) {
            dispMisc(pass, winPartPipe, Math.ceil((halfIn * dIn) / 128), normBuf, dummyBuf, tmpB,
              [H / 2, W, dIn, win, nWx, h * (H / 2) * W * dIn, 0]);
            dispGemm(pass, halfIn, blk.qkvW, blk.qkvB, tmpB, tmpA);
            dispMisc(pass, maxpoolPipe, Math.ceil((halfOut * dOut) / 128), tmpA, dummyBuf, qPoolBuf,
              [halfWin, win, win, dOut, 3 * dOut, 0, 0]);
            dispAttn(pass, 96, outWin * outWin, win * win, heads, halfWin,
              qPoolBuf, tmpA, tmpA, tmpB, dOut, 3 * dOut, 3 * dOut, 0, dOut, 2 * dOut, 0, dOut);
            dispMisc(pass, winUnpartPipe, Math.ceil((halfOut * dOut) / 128), tmpB, dummyBuf, normBuf,
              [oH / 2, oW, dOut, outWin, nWx, 0, h * (oH / 2) * oW * dOut]);
          }
        } else {
          dispMisc(pass, winPartPipe, Math.ceil((winM * dIn) / 128), normBuf, dummyBuf, tmpB,
            [H, W, dIn, win, nWx, 0, 0]);
          dispGemm(pass, winM, blk.qkvW, blk.qkvB, tmpB, tmpA);
          if (isPool) {
            dispMisc(pass, maxpoolPipe, Math.ceil((outWinM * dOut) / 128), tmpA, dummyBuf, qPoolBuf,
              [numWin, win, win, dOut, 3 * dOut, 0, 0]);
            dispAttn(pass, 96, outWin * outWin, win * win, heads, numWin,
              qPoolBuf, tmpA, tmpA, tmpB, dOut, 3 * dOut, 3 * dOut, 0, dOut, 2 * dOut, 0, dOut);
          } else {
            dispAttn(pass, 96, win * win, win * win, heads, numWin,
              tmpA, tmpA, tmpA, tmpB, 3 * dOut, 3 * dOut, 3 * dOut, 0, dOut, 2 * dOut, 0, dOut);
          }
          dispMisc(pass, winUnpartPipe, Math.ceil((oM * dOut) / 128), tmpB, dummyBuf, normBuf,
            [oH, oW, dOut, outWin, nWx, 0, 0]);
        }

        if (isPool) {
          // shortcut is in othX -> write attnProj+shortcut into curX
          dispGemm(pass, oM, blk.attnProjW, blk.attnProjB, normBuf, curX, EPI_RES, othX);
        } else {
          dispGemm(pass, oM, blk.attnProjW, blk.attnProjB, normBuf, othX, EPI_RES, curX);
          swapX();
        }
      }

      dispLN(pass, oM, dOut, blk.norm2W, blk.norm2B, curX, normBuf, 1e-6);
      dispGemm(pass, oM, blk.mlp0W, blk.mlp0B, normBuf, tmpA, EPI_GELU);
      dispGemm(pass, oM, blk.mlp1W, blk.mlp1B, tmpA, othX, EPI_RES, curX);
      swapX();

      if (stageEnds.has(i)) {
        const s = stageEnds.get(i);
        pass.end();
        enc.copyBufferToBuffer(curX, 0, stgBufs[s], 0, oM * dOut * elemBytes);
        pass = enc.beginComputePass();
      }
      // Yield between heavy stages so non-preempting mobile GPUs stay responsive
      if (i === 0 || i === 2 || i === 7) {
        await flush();
      }
    }

    // 3. FPN neck: run level 0 (256x256) in tmpA -> hr0Buf before reusing tmpA for level 3->2 add
    dispGemm(pass, 256 * 256, L.neckW[3], L.neckB[3], stgBufs[0], tmpA);
    dispGemm(pass, 256 * 256, L.convS0W, L.convS0B, tmpA, hr0Buf);
    const fpnHW = [256, 128, 64, 32];
    for (let k = 0; k < 3; k++) {
      const s = 3 - k;
      const hw = fpnHW[s];
      dispGemm(pass, hw * hw, L.neckW[k], L.neckB[k], stgBufs[s], fpnBufs[s]);
    }
    dispGemm(pass, 128 * 128, L.convS1W, L.convS1B, fpnBufs[1], hr1Buf);
    dispMisc(pass, addPipe, Math.ceil((64 * 64 * 256) / 128), fpnBufs[2], fpnBufs[3], tmpA,
      [64 * 64 * 256, 2, 0, 0, 32, 32, 256, 0]);
    dispMisc(pass, addPipe, Math.ceil((64 * 64 * 256) / 128), tmpA, dummyBuf, embBuf,
      [64 * 64 * 256, 1, 0, L.noMemEmbed, 256, 0, 0, 0]);

    pass.end();
    device.queue.submit([enc.finish()]);
    await waitDone();
  }

  async function decode(points, maskInputF32) {
    if (deviceLostErr) throw deviceLostErr;
    uboIdx = 0;
    const { tokens, S } = buildPromptTokens(f32Arr, L, points);
    device.queue.writeBuffer(decTokBuf, 0, f16 ? f32ToF16Array(tokens) : tokens);
    const hasMask = Boolean(maskInputF32);
    if (hasMask) device.queue.writeBuffer(decMaskInF32, 0, maskInputF32);

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();

    if (hasMask) {
      if (f16) dispCast(pass, castFromFPipe, 65536, decMaskInF32, decMaskInT);
      const mInBuf = f16 ? decMaskInT : decMaskInF32;
      dispConv2x2(pass, 256, 256, 1, 4, 0, 272, mInBuf, tmpA);
      dispLN(pass, 128 * 128, 4, L.maskD1W, L.maskD1B, tmpA, tmpB, 1e-6);
      dispMisc(pass, geluPipe, Math.ceil((128 * 128 * 4) / 128), tmpB, dummyBuf, tmpA, [128 * 128 * 4, 0, 0]);
      dispConv2x2(pass, 128, 128, 4, 16, 16, 276, tmpA, tmpB);
      dispLN(pass, 64 * 64, 16, L.maskD4W, L.maskD4B, tmpB, tmpA, 1e-6);
      dispMisc(pass, geluPipe, Math.ceil((64 * 64 * 16) / 128), tmpA, dummyBuf, tmpB, [64 * 64 * 16, 0, 0]);
      dispGemm(pass, 4096, L.maskD6W, L.maskD6B, tmpB, decSrcBuf, EPI_RES, embBuf);
    } else {
      dispMisc(pass, addPipe, Math.ceil((4096 * 256) / 128), embBuf, dummyBuf, decSrcBuf,
        [4096 * 256, 1, 0, L.noMask, 256, 0, 0, 0]);
    }
    pass.end();
    enc.copyBufferToBuffer(decTokBuf, 0, decQBuf, 0, S * 256 * elemBytes);
    enc.copyBufferToBuffer(decSrcBuf, 0, decKeysBuf, 0, 4096 * 256 * elemBytes);
    const pass2 = enc.beginComputePass();

    let curQ = decQBuf, othQ = decQBuf2;
    let curK = decKeysBuf, othK = decSrcBuf;
    const swapQ = () => { const t = curQ; curQ = othQ; othQ = t; };
    const swapK = () => { const t = curK; curK = othK; othK = t; };

    for (let i = 0; i < 2; i++) {
      const t = L.twBlocks[i];
      if (i === 0) {
        dispGemm(pass2, S, t.saQ, t.saQB, curQ, decQProj);
        dispGemm(pass2, S, t.saK, t.saKB, curQ, decKProj);
        dispGemm(pass2, S, t.saV, t.saVB, curQ, decVProj);
        dispAttn(pass2, 32, S, S, 8, 1, decQProj, decKProj, decVProj, decAttnO, 256, 256, 256, 0, 0, 0, 0, 256);
        dispGemm(pass2, S, t.saO, t.saOB, decAttnO, decTmpQ2);
        dispLN(pass2, S, 256, t.n1W, t.n1B, decTmpQ2, curQ, 1e-5);
      } else {
        dispMisc(pass2, addPipe, Math.ceil((S * 256) / 128), curQ, decTokBuf, decTmpQ2, [S * 256, 0, 0, 0, 0, 0, 0, 0]);
        dispGemm(pass2, S, t.saQ, t.saQB, decTmpQ2, decQProj);
        dispGemm(pass2, S, t.saK, t.saKB, decTmpQ2, decKProj);
        dispGemm(pass2, S, t.saV, t.saVB, curQ, decVProj);
        dispAttn(pass2, 32, S, S, 8, 1, decQProj, decKProj, decVProj, decAttnO, 256, 256, 256, 0, 0, 0, 0, 256);
        dispGemm(pass2, S, t.saO, t.saOB, decAttnO, othQ, EPI_RES, curQ);
        swapQ();
        dispLN(pass2, S, 256, t.n1W, t.n1B, curQ, othQ, 1e-5);
        swapQ();
      }

      dispMisc(pass2, addPipe, Math.ceil((S * 256) / 128), curQ, decTokBuf, decTmpQ2, [S * 256, 0, 0, 0, 0, 0, 0, 0]);
      dispMisc(pass2, addPipe, Math.ceil((4096 * 256) / 128), curK, densePEBuf, decKpeBuf, [4096 * 256, 0, 0, 0, 0, 0, 0, 0]);
      dispGemm(pass2, S, t.t2iQ, t.t2iQB, decTmpQ2, decQProj);
      dispGemm(pass2, 4096, t.t2iK, t.t2iKB, decKpeBuf, decImgK);
      dispGemm(pass2, 4096, t.t2iV, t.t2iVB, curK, decImgV);
      dispAttn(pass2, 16, S, 4096, 8, 1, decQProj, decImgK, decImgV, decAttnO, 128, 128, 128, 0, 0, 0, 0, 128);
      dispGemm(pass2, S, t.t2iO, t.t2iOB, decAttnO, othQ, EPI_RES, curQ);
      swapQ();
      dispLN(pass2, S, 256, t.n2W, t.n2B, curQ, othQ, 1e-5);
      swapQ();

      dispGemm(pass2, S, t.mlp0, t.mlp0B, curQ, decTmpQ, EPI_RELU);
      dispGemm(pass2, S, t.mlp1, t.mlp1B, decTmpQ, othQ, EPI_RES, curQ);
      swapQ();
      dispLN(pass2, S, 256, t.n3W, t.n3B, curQ, othQ, 1e-5);
      swapQ();

      dispMisc(pass2, addPipe, Math.ceil((S * 256) / 128), curQ, decTokBuf, decTmpQ2, [S * 256, 0, 0, 0, 0, 0, 0, 0]);
      dispGemm(pass2, 4096, t.i2tQ, t.i2tQB, decKpeBuf, decImgQ);
      dispGemm(pass2, S, t.i2tK, t.i2tKB, decTmpQ2, decKProj);
      dispGemm(pass2, S, t.i2tV, t.i2tVB, curQ, decVProj);
      dispAttn(pass2, 16, 4096, S, 8, 1, decImgQ, decKProj, decVProj, decImgAO, 128, 128, 128, 0, 0, 0, 0, 128);
      dispGemm(pass2, 4096, t.i2tO, t.i2tOB, decImgAO, othK, EPI_RES, curK);
      swapK();
      dispLN(pass2, 4096, 256, t.n4W, t.n4B, curK, othK, 1e-5);
      swapK();
    }

    // Final token -> image attention
    dispMisc(pass2, addPipe, Math.ceil((S * 256) / 128), curQ, decTokBuf, decTmpQ2, [S * 256, 0, 0, 0, 0, 0, 0, 0]);
    dispMisc(pass2, addPipe, Math.ceil((4096 * 256) / 128), curK, densePEBuf, decKpeBuf, [4096 * 256, 0, 0, 0, 0, 0, 0, 0]);
    dispGemm(pass2, S, L.finT2i.q, L.finT2i.qB, decTmpQ2, decQProj);
    dispGemm(pass2, 4096, L.finT2i.k, L.finT2i.kB, decKpeBuf, decImgK);
    dispGemm(pass2, 4096, L.finT2i.v, L.finT2i.vB, curK, decImgV);
    dispAttn(pass2, 16, S, 4096, 8, 1, decQProj, decImgK, decImgV, decAttnO, 128, 128, 128, 0, 0, 0, 0, 128);
    dispGemm(pass2, S, L.finT2i.o, L.finT2i.oB, decAttnO, othQ, EPI_RES, curQ);
    swapQ();
    dispLN(pass2, S, 256, L.normFinalW, L.normFinalB, curQ, othQ, 1e-5);
    swapQ();

    // Upscaling: dc1 + hr1 -> LN2d -> GELU -> dc2 + hr0 -> GELU (no aliasing!)
    dispGemm(pass2, 4096, L.dc1W, -1, curK, decUp1);
    dispMisc(pass2, shufflePipe, Math.ceil((128 * 128 * 64) / 128), decUp1, hr1Buf, decUp1Out,
      [64, 64, 64, L.dc1B, 0, 0, 0, 0]);
    dispLN(pass2, 128 * 128, 64, L.dc1LnW, L.dc1LnB, decUp1Out, tmpB, 1e-6);
    dispMisc(pass2, geluPipe, Math.ceil((128 * 128 * 64) / 128), tmpB, dummyBuf, decUp1Out,
      [128 * 128 * 64, 0, 0]);
    dispGemm(pass2, 16384, L.dc2W, -1, decUp1Out, decUp2);
    dispMisc(pass2, shufflePipe, Math.ceil((256 * 256 * 32) / 128), decUp2, hr0Buf, decUp2Out,
      [128, 128, 32, L.dc2B, 0, 1, 0, 0]);

    // Hypernetworks (rows 2..5 of curQ -> 4 x 32 -> decHyper)
    for (let i = 0; i < 4; i++) {
      const aOff = (2 + i) * 256;
      dispGemm(pass2, 1, L.hyperW[i][0], L.hyperB[i][0], curQ, decHyperT, EPI_RELU, dummyBuf, aOff, 0);
      dispGemm(pass2, 1, L.hyperW[i][1], L.hyperB[i][1], decHyperT, decTmpQ2, EPI_RELU);
      dispGemm(pass2, 1, L.hyperW[i][2], L.hyperB[i][2], decTmpQ2, decHyper, EPI_NONE, dummyBuf, 0, i * 32);
    }

    // IoU prediction head (row 1 of curQ -> 4 scores)
    dispGemm(pass2, 1, L.iouW[0], L.iouB[0], curQ, decIouT, EPI_RELU, dummyBuf, 256, 0);
    dispGemm(pass2, 1, L.iouW[1], L.iouB[1], decIouT, decTmpQ2, EPI_RELU);
    dispGemm(pass2, 1, L.iouW[2], L.iouB[2], decTmpQ2, decIou);

    // Mask dot product: hyper_in[1..3] x decUp2Out -> [3, 65536] clamped [-32, 32]
    dispMisc(pass2, maskDotPipe, Math.ceil(65536 / 128), decHyper, decUp2Out, decMaskOutT, [0, 0, 0], 3);

    if (f16) {
      dispCast(pass2, castToFPipe, 3 * 65536, decMaskOutT, decMaskOutF32);
      dispCast(pass2, castToFPipe, 4, decIou, decIouOutF32);
    }
    pass2.end();

    const maskSrc = f16 ? decMaskOutF32 : decMaskOutT;
    const iouSrc = f16 ? decIouOutF32 : decIou;
    enc.copyBufferToBuffer(maskSrc, 0, readMaskBuf, 0, 3 * 65536 * 4);
    enc.copyBufferToBuffer(iouSrc, 0, readIouBuf, 0, 16);
    device.queue.submit([enc.finish()]);

    await Promise.race([
      Promise.all([
        readMaskBuf.mapAsync(GPUMapMode.READ),
        readIouBuf.mapAsync(GPUMapMode.READ),
      ]),
      onDeviceLost,
    ]);
    const masks = new Float32Array(readMaskBuf.getMappedRange().slice(0));
    const iouRaw = new Float32Array(readIouBuf.getMappedRange().slice(0));
    readMaskBuf.unmap();
    readIouBuf.unmap();

    // Sigmoid + slice [1:] for multimask_output=True
    const iouPredictions = new Float32Array(3);
    for (let i = 0; i < 3; i++) iouPredictions[i] = 1 / (1 + Math.exp(-iouRaw[i + 1]));

    return { masks, dims: [1, 3, 256, 256], iouPredictions };
  }

  return {
    info: { backend: "webgpu", f16 },
    encode,
    decode,
    destroy: () => {
      destroying = true;
      device.destroy();
    },
  };
}
