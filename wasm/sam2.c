// Standalone SAM2 Hiera-Tiny WASM SIMD128 runtime (zero JS glue, zero ORT).
// Matches scripts/export_sam2.py weight format and app/sam2-webgpu.js math.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wasm_simd128.h>

#define MAGIC 0x324D4153u
#define EPI_NONE 0
#define EPI_GELU 1
#define EPI_RELU 2
#define EPI_RES  3

#define PI_F 3.14159265358979323846f
#define TWO_PI_F 6.28318530717958647692f
#define INV_SQRT2 0.70710678118654752440f

static const int BLOCK_DIMS[12]     = {96, 96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768};
static const int BLOCK_OUT_DIMS[12] = {96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 768, 768};
static const int BLOCK_HEADS[12]    = {1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 8, 8};
static const int BLOCK_WINDOWS[12]  = {8, 8, 4, 4, 14, 14, 14, 14, 14, 14, 14, 7};
static const int BLOCK_HW[12]       = {256, 256, 128, 128, 64, 64, 64, 64, 64, 64, 64, 32};
static const int BLOCK_POOL[12]     = {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0};
static const int BLOCK_GLOBAL[12]   = {0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0};
static const int FPN_DIMS[4]        = {768, 384, 192, 96};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3ffu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline float gelu_f(float x) {
    float s = x * INV_SQRT2;
    return 0.5f * x * (1.0f + erff(s));
}

// ── Weights state ────────────────────────────────────────────────────────────
typedef struct {
    const float *projW, *projB;
    const float *qkvW, *qkvB;
    const float *attnProjW, *attnProjB;
    const float *norm1W, *norm1B;
    const float *norm2W, *norm2B;
    const float *mlp0W, *mlp0B;
    const float *mlp1W, *mlp1B;
} BlockW;

typedef struct {
    const float *saQ, *saQB, *saK, *saKB, *saV, *saVB, *saO, *saOB;
    const float *n1W, *n1B;
    const float *t2iQ, *t2iQB, *t2iK, *t2iKB, *t2iV, *t2iVB, *t2iO, *t2iOB;
    const float *n2W, *n2B;
    const float *mlp0, *mlp0B, *mlp1, *mlp1B;
    const float *n3W, *n3B, *n4W, *n4B;
    const float *i2tQ, *i2tQB, *i2tK, *i2tKB, *i2tV, *i2tVB, *i2tO, *i2tOB;
} TwBlockW;

static struct {
    int ready;
    float *wbuf;     // unpacked fp32 weights
    float *f32p;     // copied fp32 params
    float *posEmbed; // [256*256, 96]
    float *densePE;  // [64*64, 256]

    // Encoder pointers
    const float *patchW, *patchB;
    BlockW blocks[12];
    const float *neckW[4], *neckB[4];
    const float *convS0W, *convS0B, *convS1W, *convS1B;
    const float *posRaw, *posWin, *noMemEmbed;

    // Decoder pointers
    const float *maskD0W, *maskD0B, *maskD1W, *maskD1B;
    const float *maskD3W, *maskD3B, *maskD4W, *maskD4B;
    const float *maskD6W, *maskD6B;
    TwBlockW tw[2];
    const float *finQ, *finQB, *finK, *finKB, *finV, *finVB, *finO, *finOB;
    const float *normFinalW, *normFinalB;
    const float *dc1W, *dc1B, *dc1LnW, *dc1LnB, *dc2W, *dc2B;
    const float *hyperW[4][3], *hyperB[4][3];
    const float *iouW[3], *iouB[3];
    const float *gauss, *ptEmbeds[4], *notAPt, *noMask;
    const float *objScoreTok, *iouTok, *maskToks;

    // Reusable buffers (zero per-call malloc/free)
    float *xBuf, *normBuf, *tmpA, *tmpB, *qPool;
    float *stg[4], *fpn[4];
    float *hr0, *hr1, *emb;
    float *packB; // GEMM B-panel scratch
} S;

// ── Math kernels (SIMD128) ───────────────────────────────────────────────────
#define KC 128
#define NC 128

static void gemm(int M, int N, int K, const float *A, const float *W, const float *bias,
                 float *C, const float *aux, int epi) {
    // C[M, N] = epi(A[M, K] * W[N, K]^T + bias[N])
    float *B = S.packB;
    // Special fast path for tiny M (decoder token ops, M <= 4)
    if (M <= 4) {
        for (int m = 0; m < M; m++) {
            const float *am = A + m * K;
            float *cm = C + m * N;
            for (int n = 0; n < N; n++) {
                const float *wn = W + n * K;
                v128_t acc = wasm_f32x4_splat(0.0f);
                int k = 0;
                for (; k + 4 <= K; k += 4) {
                    acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(am + k), wasm_v128_load(wn + k)));
                }
                float s = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
                        + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
                for (; k < K; k++) s += am[k] * wn[k];
                if (bias) s += bias[n];
                if (epi == EPI_RELU) s = s > 0.0f ? s : 0.0f;
                else if (epi == EPI_GELU) s = gelu_f(s);
                else if (epi == EPI_RES) s += aux[m * N + n];
                cm[n] = s;
            }
        }
        return;
    }

    // Blocked GEMM with 4x8 SIMD128 microkernel (pack W[n0..n0+nc, k0..k0+kc] -> [k, n])
    for (int n0 = 0; n0 < N; n0 += NC) {
        int nc = n0 + NC <= N ? NC : N - n0;
        for (int k0 = 0; k0 < K; k0 += KC) {
            int kc = k0 + KC <= K ? KC : K - k0;
            // Pack B panel as [kc, nc_pad8] (row = k, col = n)
            int ncp = (nc + 7) & ~7;
            for (int n = 0; n < nc; n++) {
                const float *wn = W + (n0 + n) * K + k0;
                for (int k = 0; k < kc; k++) {
                    B[k * ncp + n] = wn[k];
                }
            }
            for (int n = nc; n < ncp; n++) {
                for (int k = 0; k < kc; k++) B[k * ncp + n] = 0.0f;
            }

            int m = 0;
            for (; m + 4 <= M; m += 4) {
                const float *a0 = A + (m + 0) * K + k0;
                const float *a1 = A + (m + 1) * K + k0;
                const float *a2 = A + (m + 2) * K + k0;
                const float *a3 = A + (m + 3) * K + k0;
                for (int nb = 0; nb < ncp; nb += 8) {
                    v128_t c00, c01, c10, c11, c20, c21, c30, c31;
                    if (k0 == 0 && epi != EPI_RES) {
                        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = wasm_f32x4_splat(0.0f);
                    } else if (k0 == 0) {
                        const float *src = aux;
                        if (nb + 8 <= nc) {
                            c00 = wasm_v128_load(src + (m + 0) * N + n0 + nb);
                            c01 = wasm_v128_load(src + (m + 0) * N + n0 + nb + 4);
                            c10 = wasm_v128_load(src + (m + 1) * N + n0 + nb);
                            c11 = wasm_v128_load(src + (m + 1) * N + n0 + nb + 4);
                            c20 = wasm_v128_load(src + (m + 2) * N + n0 + nb);
                            c21 = wasm_v128_load(src + (m + 2) * N + n0 + nb + 4);
                            c30 = wasm_v128_load(src + (m + 3) * N + n0 + nb);
                            c31 = wasm_v128_load(src + (m + 3) * N + n0 + nb + 4);
                        } else {
                            float tmp[4][8] = {{0}};
                            int rem = nc - nb;
                            for (int r = 0; r < 4; r++) memcpy(tmp[r], src + (m + r) * N + n0 + nb, rem * 4);
                            c00 = wasm_v128_load(tmp[0]); c01 = wasm_v128_load(tmp[0] + 4);
                            c10 = wasm_v128_load(tmp[1]); c11 = wasm_v128_load(tmp[1] + 4);
                            c20 = wasm_v128_load(tmp[2]); c21 = wasm_v128_load(tmp[2] + 4);
                            c30 = wasm_v128_load(tmp[3]); c31 = wasm_v128_load(tmp[3] + 4);
                        }
                    } else if (nb + 8 <= nc) {
                        c00 = wasm_v128_load(C + (m + 0) * N + n0 + nb);
                        c01 = wasm_v128_load(C + (m + 0) * N + n0 + nb + 4);
                        c10 = wasm_v128_load(C + (m + 1) * N + n0 + nb);
                        c11 = wasm_v128_load(C + (m + 1) * N + n0 + nb + 4);
                        c20 = wasm_v128_load(C + (m + 2) * N + n0 + nb);
                        c21 = wasm_v128_load(C + (m + 2) * N + n0 + nb + 4);
                        c30 = wasm_v128_load(C + (m + 3) * N + n0 + nb);
                        c31 = wasm_v128_load(C + (m + 3) * N + n0 + nb + 4);
                    } else {
                        float tmp[4][8] = {{0}};
                        int rem = nc - nb;
                        for (int r = 0; r < 4; r++) memcpy(tmp[r], C + (m + r) * N + n0 + nb, rem * 4);
                        c00 = wasm_v128_load(tmp[0]); c01 = wasm_v128_load(tmp[0] + 4);
                        c10 = wasm_v128_load(tmp[1]); c11 = wasm_v128_load(tmp[1] + 4);
                        c20 = wasm_v128_load(tmp[2]); c21 = wasm_v128_load(tmp[2] + 4);
                        c30 = wasm_v128_load(tmp[3]); c31 = wasm_v128_load(tmp[3] + 4);
                    }
                    const float *bp = B + nb;
                    for (int k = 0; k < kc; k++, bp += ncp) {
                        v128_t b0 = wasm_v128_load(bp);
                        v128_t b1 = wasm_v128_load(bp + 4);
                        v128_t va0 = wasm_f32x4_splat(a0[k]);
                        c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(va0, b0));
                        c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(va0, b1));
                        v128_t va1 = wasm_f32x4_splat(a1[k]);
                        c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(va1, b0));
                        c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(va1, b1));
                        v128_t va2 = wasm_f32x4_splat(a2[k]);
                        c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(va2, b0));
                        c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(va2, b1));
                        v128_t va3 = wasm_f32x4_splat(a3[k]);
                        c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(va3, b0));
                        c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(va3, b1));
                    }
                    if (nb + 8 <= nc) {
                        wasm_v128_store(C + (m + 0) * N + n0 + nb, c00);
                        wasm_v128_store(C + (m + 0) * N + n0 + nb + 4, c01);
                        wasm_v128_store(C + (m + 1) * N + n0 + nb, c10);
                        wasm_v128_store(C + (m + 1) * N + n0 + nb + 4, c11);
                        wasm_v128_store(C + (m + 2) * N + n0 + nb, c20);
                        wasm_v128_store(C + (m + 2) * N + n0 + nb + 4, c21);
                        wasm_v128_store(C + (m + 3) * N + n0 + nb, c30);
                        wasm_v128_store(C + (m + 3) * N + n0 + nb + 4, c31);
                    } else {
                        float tmp[4][8];
                        wasm_v128_store(tmp[0], c00); wasm_v128_store(tmp[0] + 4, c01);
                        wasm_v128_store(tmp[1], c10); wasm_v128_store(tmp[1] + 4, c11);
                        wasm_v128_store(tmp[2], c20); wasm_v128_store(tmp[2] + 4, c21);
                        wasm_v128_store(tmp[3], c30); wasm_v128_store(tmp[3] + 4, c31);
                        int rem = nc - nb;
                        for (int r = 0; r < 4; r++) {
                            memcpy(C + (m + r) * N + n0 + nb, tmp[r], rem * 4);
                        }
                    }
                }
            }
            // Tail rows
            for (; m < M; m++) {
                const float *am = A + m * K + k0;
                for (int nb = 0; nb < ncp; nb += 8) {
                    v128_t c0, c1;
                    if (k0 == 0 && epi != EPI_RES) {
                        c0 = c1 = wasm_f32x4_splat(0.0f);
                    } else {
                        const float *src = (k0 == 0) ? aux : C;
                        if (nb + 8 <= nc) {
                            c0 = wasm_v128_load(src + m * N + n0 + nb);
                            c1 = wasm_v128_load(src + m * N + n0 + nb + 4);
                        } else {
                            float tmp[8] = {0};
                            memcpy(tmp, src + m * N + n0 + nb, (nc - nb) * 4);
                            c0 = wasm_v128_load(tmp); c1 = wasm_v128_load(tmp + 4);
                        }
                    }
                    const float *bp = B + nb;
                    for (int k = 0; k < kc; k++, bp += ncp) {
                        v128_t va = wasm_f32x4_splat(am[k]);
                        c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(va, wasm_v128_load(bp)));
                        c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(va, wasm_v128_load(bp + 4)));
                    }
                    if (nb + 8 <= nc) {
                        wasm_v128_store(C + m * N + n0 + nb, c0);
                        wasm_v128_store(C + m * N + n0 + nb + 4, c1);
                    } else {
                        float tmp[8];
                        wasm_v128_store(tmp, c0); wasm_v128_store(tmp + 4, c1);
                        memcpy(C + m * N + n0 + nb, tmp, (nc - nb) * 4);
                    }
                }
            }
        }
    }

    // Apply bias + epilogue (EPI_RES already accumulated aux at k0 == 0)
    if (bias || (epi != EPI_NONE && epi != EPI_RES)) {
        for (int m = 0; m < M; m++) {
            float *cm = C + m * N;
            if (epi == EPI_RELU) {
                for (int n = 0; n < N; n++) {
                    float v = cm[n] + (bias ? bias[n] : 0.0f);
                    cm[n] = v > 0.0f ? v : 0.0f;
                }
            } else if (epi == EPI_GELU) {
                for (int n = 0; n < N; n++) cm[n] = gelu_f(cm[n] + (bias ? bias[n] : 0.0f));
            } else if (bias) {
                for (int n = 0; n < N; n++) cm[n] += bias[n];
            }
        }
    }
}

static void layer_norm(int M, int C, const float *x, const float *w, const float *b, float *y, float eps) {
    float invC = 1.0f / (float)C;
    for (int m = 0; m < M; m++) {
        const float *xm = x + m * C;
        float *ym = y + m * C;
        float sum = 0.0f;
        for (int c = 0; c < C; c++) sum += xm[c];
        float mean = sum * invC;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = xm[c] - mean; var += d * d; }
        float inv = 1.0f / sqrtf(var * invC + eps);
        for (int c = 0; c < C; c++) ym[c] = (xm[c] - mean) * inv * w[c] + b[c];
    }
}

static void flash_attn(int Nq, int Nkv, int heads, int hd, int numWin,
                       const float *Q, const float *K, const float *V, float *O,
                       int qStride, int kStride, int vStride, int oStride) {
    float scale = 1.0f / sqrtf((float)hd);
    float acc[96];
    for (int win = 0; win < numWin; win++) {
        const float *qW = Q + win * Nq * qStride;
        const float *kW = K + win * Nkv * kStride;
        const float *vW = V + win * Nkv * vStride;
        float *oW = O + win * Nq * oStride;
        for (int h = 0; h < heads; h++) {
            int hOff = h * hd;
            for (int qi = 0; qi < Nq; qi++) {
                const float *qp = qW + qi * qStride + hOff;
                for (int d = 0; d < hd; d++) acc[d] = 0.0f;
                float m = -1e30f, l = 0.0f;
                for (int ki = 0; ki < Nkv; ki++) {
                    const float *kp = kW + ki * kStride + hOff;
                    v128_t dotv = wasm_f32x4_splat(0.0f);
                    for (int d = 0; d < hd; d += 4) {
                        dotv = wasm_f32x4_add(dotv, wasm_f32x4_mul(wasm_v128_load(qp + d), wasm_v128_load(kp + d)));
                    }
                    float dot = (wasm_f32x4_extract_lane(dotv, 0) + wasm_f32x4_extract_lane(dotv, 1)
                               + wasm_f32x4_extract_lane(dotv, 2) + wasm_f32x4_extract_lane(dotv, 3)) * scale;
                    float mn = dot > m ? dot : m;
                    float alpha = expf(m - mn);
                    float w = expf(dot - mn);
                    l = l * alpha + w;
                    const float *vp = vW + ki * vStride + hOff;
                    v128_t av = wasm_f32x4_splat(alpha);
                    v128_t wv = wasm_f32x4_splat(w);
                    for (int d = 0; d < hd; d += 4) {
                        v128_t ac = wasm_v128_load(acc + d);
                        ac = wasm_f32x4_add(wasm_f32x4_mul(ac, av), wasm_f32x4_mul(wv, wasm_v128_load(vp + d)));
                        wasm_v128_store(acc + d, ac);
                    }
                    m = mn;
                }
                float inv = 1.0f / l;
                float *op = oW + qi * oStride + hOff;
                for (int d = 0; d < hd; d++) op[d] = acc[d] * inv;
            }
        }
    }
}

static void win_part(int H, int W, int C, int win, const float *in, float *out) {
    int nWy = (H + win - 1) / win, nWx = (W + win - 1) / win;
    int ww = win * win;
    for (int wy = 0; wy < nWy; wy++) {
        for (int wx = 0; wx < nWx; wx++) {
            int wIdx = wy * nWx + wx;
            for (int ry = 0; ry < win; ry++) {
                int y = wy * win + ry;
                for (int rx = 0; rx < win; rx++) {
                    int x = wx * win + rx;
                    float *dst = out + (wIdx * ww + ry * win + rx) * C;
                    if (y < H && x < W) memcpy(dst, in + (y * W + x) * C, C * 4);
                    else memset(dst, 0, C * 4);
                }
            }
        }
    }
}

static void win_unpart(int H, int W, int C, int win, const float *in, float *out) {
    int nWx = (W + win - 1) / win;
    int ww = win * win;
    for (int y = 0; y < H; y++) {
        int wy = y / win, ry = y % win;
        for (int x = 0; x < W; x++) {
            int wx = x / win, rx = x % win;
            int wIdx = wy * nWx + wx;
            memcpy(out + (y * W + x) * C, in + (wIdx * ww + ry * win + rx) * C, C * 4);
        }
    }
}

static void maxpool2(int nB, int H, int W, int C, int inStride, const float *in, float *out) {
    int oH = H / 2, oW = W / 2;
    for (int b = 0; b < nB; b++) {
        const float *ib = in + b * H * W * inStride;
        float *ob = out + b * oH * oW * C;
        for (int oy = 0; oy < oH; oy++) {
            for (int ox = 0; ox < oW; ox++) {
                const float *p0 = ib + (oy * 2 * W + ox * 2) * inStride;
                const float *p1 = p0 + inStride;
                const float *p2 = p0 + W * inStride;
                const float *p3 = p2 + inStride;
                float *d = ob + (oy * oW + ox) * C;
                for (int c = 0; c < C; c++) {
                    float m0 = p0[c] > p1[c] ? p0[c] : p1[c];
                    float m1 = p2[c] > p3[c] ? p2[c] : p3[c];
                    d[c] = m0 > m1 ? m0 : m1;
                }
            }
        }
    }
}

static float cubic_w(float x) {
    const float a = -0.75f;
    float ax = fabsf(x);
    if (ax <= 1.0f) return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    if (ax < 2.0f) return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
    return 0.0f;
}

static void build_pos_embed(void) {
    const int C = 96, S0 = 7, S1 = 256;
    int idx[256 * 4];
    float wts[256 * 4];
    for (int i = 0; i < S1; i++) {
        float src = (i + 0.5f) * ((float)S0 / (float)S1) - 0.5f;
        int base = (int)floorf(src);
        float t = src - (float)base;
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            int j = base - 1 + k;
            if (j < 0) j = 0;
            if (j >= S0) j = S0 - 1;
            idx[i * 4 + k] = j;
            float w = cubic_w(t - (float)(-1 + k));
            wts[i * 4 + k] = w;
            sum += w;
        }
        float inv = 1.0f / sum;
        for (int k = 0; k < 4; k++) wts[i * 4 + k] *= inv;
    }
    float *tmp = (float *)malloc(C * S0 * S1 * 4);
    for (int c = 0; c < C; c++) {
        for (int y = 0; y < S0; y++) {
            for (int x = 0; x < S1; x++) {
                float s = 0.0f;
                for (int k = 0; k < 4; k++) {
                    s += S.posRaw[(c * S0 + y) * S0 + idx[x * 4 + k]] * wts[x * 4 + k];
                }
                tmp[(c * S0 + y) * S1 + x] = s;
            }
        }
    }
    for (int y = 0; y < S1; y++) {
        int wy = y & 7;
        for (int x = 0; x < S1; x++) {
            int wx = x & 7;
            float *out = S.posEmbed + (y * S1 + x) * C;
            for (int c = 0; c < C; c++) {
                float s = 0.0f;
                for (int k = 0; k < 4; k++) {
                    s += tmp[(c * S0 + idx[y * 4 + k]) * S1 + x] * wts[y * 4 + k];
                }
                out[c] = s + S.posWin[(c * 8 + wy) * 8 + wx];
            }
        }
    }
    free(tmp);
}

static void build_dense_pe(void) {
    const int SZ = 64;
    for (int y = 0; y < SZ; y++) {
        float yn = 2.0f * ((y + 0.5f) / (float)SZ) - 1.0f;
        for (int x = 0; x < SZ; x++) {
            float xn = 2.0f * ((x + 0.5f) / (float)SZ) - 1.0f;
            float *out = S.densePE + (y * SZ + x) * 256;
            for (int j = 0; j < 128; j++) {
                float a = (xn * S.gauss[j] + yn * S.gauss[128 + j]) * TWO_PI_F;
                out[j] = sinf(a);
                out[128 + j] = cosf(a);
            }
        }
    }
}

// ── Exported API ─────────────────────────────────────────────────────────────
void *sam_malloc(size_t n) { return malloc(n); }
void sam_free(void *p) { free(p); }

int sam_init(const uint8_t *buf, size_t len) {
    if (len < 16) return -1;
    uint32_t hdr[4];
    memcpy(hdr, buf, 16);
    if (hdr[0] != MAGIC) return -2;
    uint32_t f16Count = hdr[2], f32Count = hdr[3];
    if (16 + (size_t)f16Count * 2 + (size_t)f32Count * 4 > len) return -3;

    const uint16_t *f16 = (const uint16_t *)(buf + 16);
    const float *f32Src = (const float *)(buf + 16 + (size_t)f16Count * 2);

    S.wbuf = (float *)malloc((size_t)f16Count * 4);
    S.f32p = (float *)malloc((size_t)f32Count * 4);
    if (!S.wbuf || !S.f32p) return -4;
    for (uint32_t i = 0; i < f16Count; i++) S.wbuf[i] = fp16_to_f32(f16[i]);
    memcpy(S.f32p, f32Src, (size_t)f32Count * 4);

    // Map pointers in exact export order
    const float *wp = S.wbuf, *bp = S.f32p;
    #define TAKE_W(n) (wp += (n), wp - (n))
    #define TAKE_B(n) (bp += (n), bp - (n))

    S.patchW = TAKE_W(96 * 3 * 7 * 7);
    for (int i = 0; i < 12; i++) {
        int dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
        if (BLOCK_POOL[i]) S.blocks[i].projW = TAKE_W(dOut * dIn);
        S.blocks[i].qkvW = TAKE_W(3 * dOut * dIn);
        S.blocks[i].attnProjW = TAKE_W(dOut * dOut);
        S.blocks[i].mlp0W = TAKE_W(4 * dOut * dOut);
        S.blocks[i].mlp1W = TAKE_W(dOut * 4 * dOut);
    }
    for (int k = 0; k < 4; k++) S.neckW[k] = TAKE_W(256 * FPN_DIMS[k]);
    S.convS0W = TAKE_W(32 * 256);
    S.convS1W = TAKE_W(64 * 256);
    S.maskD0W = TAKE_W(16);
    S.maskD3W = TAKE_W(256);
    S.maskD6W = TAKE_W(256 * 16);
    for (int i = 0; i < 2; i++) {
        TwBlockW *t = &S.tw[i];
        t->saQ = TAKE_W(256*256); t->saK = TAKE_W(256*256); t->saV = TAKE_W(256*256); t->saO = TAKE_W(256*256);
        t->t2iQ = TAKE_W(128*256); t->t2iK = TAKE_W(128*256); t->t2iV = TAKE_W(128*256); t->t2iO = TAKE_W(256*128);
        t->mlp0 = TAKE_W(2048*256); t->mlp1 = TAKE_W(256*2048);
        t->i2tQ = TAKE_W(128*256); t->i2tK = TAKE_W(128*256); t->i2tV = TAKE_W(128*256); t->i2tO = TAKE_W(256*128);
    }
    S.finQ = TAKE_W(128*256); S.finK = TAKE_W(128*256); S.finV = TAKE_W(128*256); S.finO = TAKE_W(256*128);
    S.dc1W = TAKE_W(256*256);
    S.dc2W = TAKE_W(128*64);
    for (int i = 0; i < 4; i++) {
        S.hyperW[i][0] = TAKE_W(256*256);
        S.hyperW[i][1] = TAKE_W(256*256);
        S.hyperW[i][2] = TAKE_W(32*256);
    }
    S.iouW[0] = TAKE_W(256*256);
    S.iouW[1] = TAKE_W(256*256);
    S.iouW[2] = TAKE_W(4*256);

    S.patchB = TAKE_B(96);
    for (int i = 0; i < 12; i++) {
        int dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
        S.blocks[i].norm1W = TAKE_B(dIn); S.blocks[i].norm1B = TAKE_B(dIn);
        if (BLOCK_POOL[i]) S.blocks[i].projB = TAKE_B(dOut);
        S.blocks[i].qkvB = TAKE_B(3 * dOut);
        S.blocks[i].attnProjB = TAKE_B(dOut);
        S.blocks[i].norm2W = TAKE_B(dOut); S.blocks[i].norm2B = TAKE_B(dOut);
        S.blocks[i].mlp0B = TAKE_B(4 * dOut);
        S.blocks[i].mlp1B = TAKE_B(dOut);
    }
    for (int k = 0; k < 4; k++) S.neckB[k] = TAKE_B(256);
    S.convS0B = TAKE_B(32); S.convS1B = TAKE_B(64);
    S.posRaw = TAKE_B(96 * 7 * 7);
    S.posWin = TAKE_B(96 * 8 * 8);
    S.noMemEmbed = TAKE_B(256);
    S.maskD0B = TAKE_B(4); S.maskD1W = TAKE_B(4); S.maskD1B = TAKE_B(4);
    S.maskD3B = TAKE_B(16); S.maskD4W = TAKE_B(16); S.maskD4B = TAKE_B(16);
    S.maskD6B = TAKE_B(256);
    for (int i = 0; i < 2; i++) {
        TwBlockW *t = &S.tw[i];
        t->saQB = TAKE_B(256); t->saKB = TAKE_B(256); t->saVB = TAKE_B(256); t->saOB = TAKE_B(256);
        t->n1W = TAKE_B(256); t->n1B = TAKE_B(256);
        t->t2iQB = TAKE_B(128); t->t2iKB = TAKE_B(128); t->t2iVB = TAKE_B(128); t->t2iOB = TAKE_B(256);
        t->n2W = TAKE_B(256); t->n2B = TAKE_B(256);
        t->mlp0B = TAKE_B(2048); t->mlp1B = TAKE_B(256);
        t->n3W = TAKE_B(256); t->n3B = TAKE_B(256);
        t->n4W = TAKE_B(256); t->n4B = TAKE_B(256);
        t->i2tQB = TAKE_B(128); t->i2tKB = TAKE_B(128); t->i2tVB = TAKE_B(128); t->i2tOB = TAKE_B(256);
    }
    S.finQB = TAKE_B(128); S.finKB = TAKE_B(128); S.finVB = TAKE_B(128); S.finOB = TAKE_B(256);
    S.normFinalW = TAKE_B(256); S.normFinalB = TAKE_B(256);
    S.dc1B = TAKE_B(64); S.dc1LnW = TAKE_B(64); S.dc1LnB = TAKE_B(64); S.dc2B = TAKE_B(32);
    for (int i = 0; i < 4; i++) {
        S.hyperB[i][0] = TAKE_B(256);
        S.hyperB[i][1] = TAKE_B(256);
        S.hyperB[i][2] = TAKE_B(32);
    }
    S.iouB[0] = TAKE_B(256); S.iouB[1] = TAKE_B(256); S.iouB[2] = TAKE_B(4);
    S.gauss = TAKE_B(256);
    for (int i = 0; i < 4; i++) S.ptEmbeds[i] = TAKE_B(256);
    S.notAPt = TAKE_B(256);
    S.noMask = TAKE_B(256);
    S.objScoreTok = TAKE_B(256);
    S.iouTok = TAKE_B(256);
    S.maskToks = TAKE_B(4 * 256);

    S.posEmbed = (float *)malloc(256 * 256 * 96 * 4);
    S.densePE  = (float *)malloc(64 * 64 * 256 * 4);
    build_pos_embed();
    build_dense_pe();

    // Scratch buffers (reuse across calls; fpn[0]/fpn[1] reuse tmpA/tmpB to cut mobile RAM)
    S.xBuf    = (float *)malloc(65536 * 96 * 4);
    S.normBuf = (float *)malloc(65536 * 96 * 4);
    S.tmpA    = (float *)malloc(65536 * 384 * 4); // b1 qkv chunked in 2 halves; also holds fpn[0]
    S.tmpB    = (float *)malloc(65536 * 96 * 4);  // also holds fpn[1]
    S.qPool   = (float *)malloc(16384 * 192 * 4);
    S.stg[0]  = (float *)malloc(256 * 256 * 96 * 4);
    S.stg[1]  = (float *)malloc(128 * 128 * 192 * 4);
    S.stg[2]  = (float *)malloc(64 * 64 * 384 * 4);
    S.stg[3]  = (float *)malloc(32 * 32 * 768 * 4);
    S.fpn[0]  = NULL;
    S.fpn[1]  = NULL;
    S.fpn[2]  = (float *)malloc(64 * 64 * 256 * 4);
    S.fpn[3]  = (float *)malloc(32 * 32 * 256 * 4);
    S.hr0     = (float *)malloc(256 * 256 * 32 * 4);
    S.hr1     = (float *)malloc(128 * 128 * 64 * 4);
    S.emb     = (float *)malloc(64 * 64 * 256 * 4);
    S.packB   = (float *)malloc(KC * (NC + 8) * 4);

    if (!S.posEmbed || !S.densePE || !S.tmpA || !S.tmpB || !S.fpn[2] || !S.fpn[3] || !S.packB) return -5;
    S.ready = 1;
    return 0;
}

int sam_encode(const float *img) {
    if (!S.ready) return -1;
    // 1. Patch embed 7x7 s4 p3 + posEmbed -> S.xBuf [256*256, 96]
    for (int oy = 0; oy < 256; oy++) {
        for (int ox = 0; ox < 256; ox++) {
            float *dst = S.xBuf + (oy * 256 + ox) * 96;
            const float *pe = S.posEmbed + (oy * 256 + ox) * 96;
            for (int oc = 0; oc < 96; oc++) {
                float acc = S.patchB[oc] + pe[oc];
                const float *wo = S.patchW + oc * 147;
                for (int ic = 0; ic < 3; ic++) {
                    const float *imgC = img + ic * 1048576;
                    const float *wi = wo + ic * 49;
                    for (int ky = 0; ky < 7; ky++) {
                        int iy = oy * 4 + ky - 3;
                        if (iy < 0 || iy >= 1024) continue;
                        const float *row = imgC + iy * 1024;
                        for (int kx = 0; kx < 7; kx++) {
                            int ix = ox * 4 + kx - 3;
                            if (ix < 0 || ix >= 1024) continue;
                            acc += row[ix] * wi[ky * 7 + kx];
                        }
                    }
                }
                dst[oc] = acc;
            }
        }
    }

    // 2. 12 Hiera blocks
    for (int i = 0; i < 12; i++) {
        const BlockW *blk = &S.blocks[i];
        int dIn = BLOCK_DIMS[i], dOut = BLOCK_OUT_DIMS[i];
        int heads = BLOCK_HEADS[i], win = BLOCK_WINDOWS[i];
        int H = BLOCK_HW[i], W = H;
        int isPool = BLOCK_POOL[i], isGlobal = BLOCK_GLOBAL[i];
        int oH = isPool ? H / 2 : H, oW = isPool ? W / 2 : W;
        int M = H * W, oM = oH * oW;

        layer_norm(M, dIn, S.xBuf, blk->norm1W, blk->norm1B, S.normBuf, 1e-6f);
        if (isPool) {
            gemm(M, dOut, dIn, S.normBuf, blk->projW, blk->projB, S.tmpA, NULL, EPI_NONE);
            maxpool2(1, H, W, dOut, dOut, S.tmpA, S.xBuf);
        }

        if (isGlobal) {
            gemm(M, 3 * dOut, dIn, S.normBuf, blk->qkvW, blk->qkvB, S.tmpA, NULL, EPI_NONE);
            flash_attn(M, M, heads, 96, 1, S.tmpA, S.tmpA + dOut, S.tmpA + 2 * dOut, S.tmpB,
                       3 * dOut, 3 * dOut, 3 * dOut, dOut);
            gemm(M, dOut, dOut, S.tmpB, blk->attnProjW, blk->attnProjB, S.xBuf, S.xBuf, EPI_RES);
        } else {
            int nWy = (H + win - 1) / win, nWx = (W + win - 1) / win;
            int numWin = nWy * nWx;
            int winM = numWin * win * win;
            int outWin = isPool ? win / 2 : win;
            if (i == 1) {
                // Chunk b1 in 2 halves to keep tmpA <= 65536*384
                int halfWin = numWin / 2;
                int halfIn = halfWin * win * win;
                int halfOut = halfWin * outWin * outWin;
                for (int h = 0; h < 2; h++) {
                    win_part(H / 2, W, dIn, win, S.normBuf + h * (H / 2) * W * dIn, S.tmpB);
                    gemm(halfIn, 3 * dOut, dIn, S.tmpB, blk->qkvW, blk->qkvB, S.tmpA, NULL, EPI_NONE);
                    maxpool2(halfWin, win, win, dOut, 3 * dOut, S.tmpA, S.qPool);
                    flash_attn(outWin * outWin, win * win, heads, 96, halfWin,
                               S.qPool, S.tmpA + dOut, S.tmpA + 2 * dOut, S.tmpB,
                               dOut, 3 * dOut, 3 * dOut, dOut);
                    win_unpart(oH / 2, oW, dOut, outWin, S.tmpB, S.normBuf + h * (oH / 2) * oW * dOut);
                }
            } else {
                win_part(H, W, dIn, win, S.normBuf, S.tmpB);
                gemm(winM, 3 * dOut, dIn, S.tmpB, blk->qkvW, blk->qkvB, S.tmpA, NULL, EPI_NONE);
                if (isPool) {
                    maxpool2(numWin, win, win, dOut, 3 * dOut, S.tmpA, S.qPool);
                    flash_attn(outWin * outWin, win * win, heads, 96, numWin,
                               S.qPool, S.tmpA + dOut, S.tmpA + 2 * dOut, S.tmpB,
                               dOut, 3 * dOut, 3 * dOut, dOut);
                } else {
                    flash_attn(win * win, win * win, heads, 96, numWin,
                               S.tmpA, S.tmpA + dOut, S.tmpA + 2 * dOut, S.tmpB,
                               3 * dOut, 3 * dOut, 3 * dOut, dOut);
                }
                win_unpart(oH, oW, dOut, outWin, S.tmpB, S.normBuf);
            }
            gemm(oM, dOut, dOut, S.normBuf, blk->attnProjW, blk->attnProjB, S.xBuf, S.xBuf, EPI_RES);
        }

        layer_norm(oM, dOut, S.xBuf, blk->norm2W, blk->norm2B, S.normBuf, 1e-6f);
        gemm(oM, 4 * dOut, dOut, S.normBuf, blk->mlp0W, blk->mlp0B, S.tmpA, NULL, EPI_GELU);
        gemm(oM, dOut, 4 * dOut, S.tmpA, blk->mlp1W, blk->mlp1B, S.xBuf, S.xBuf, EPI_RES);

        if (i == 0) memcpy(S.stg[0], S.xBuf, (size_t)oM * dOut * 4);
        else if (i == 2) memcpy(S.stg[1], S.xBuf, (size_t)oM * dOut * 4);
        else if (i == 9) memcpy(S.stg[2], S.xBuf, (size_t)oM * dOut * 4);
        else if (i == 11) memcpy(S.stg[3], S.xBuf, (size_t)oM * dOut * 4);
    }

    // 3. FPN neck (reuse tmpA for fpn[0] and tmpB for fpn[1])
    gemm(256 * 256, 256, FPN_DIMS[3], S.stg[0], S.neckW[3], S.neckB[3], S.tmpA, NULL, EPI_NONE);
    gemm(256 * 256, 32, 256, S.tmpA, S.convS0W, S.convS0B, S.hr0, NULL, EPI_NONE);
    gemm(128 * 128, 256, FPN_DIMS[2], S.stg[1], S.neckW[2], S.neckB[2], S.tmpB, NULL, EPI_NONE);
    gemm(128 * 128, 64, 256, S.tmpB, S.convS1W, S.convS1B, S.hr1, NULL, EPI_NONE);
    gemm(32 * 32, 256, FPN_DIMS[0], S.stg[3], S.neckW[0], S.neckB[0], S.fpn[3], NULL, EPI_NONE);
    gemm(64 * 64, 256, FPN_DIMS[1], S.stg[2], S.neckW[1], S.neckB[1], S.fpn[2], NULL, EPI_NONE);
    for (int y = 0; y < 64; y++) {
        for (int x = 0; x < 64; x++) {
            float *d = S.fpn[2] + (y * 64 + x) * 256;
            const float *u = S.fpn[3] + ((y / 2) * 32 + (x / 2)) * 256;
            for (int c = 0; c < 256; c++) d[c] += u[c];
        }
    }
    for (int p = 0; p < 4096; p++) {
        for (int c = 0; c < 256; c++) S.emb[p * 256 + c] = S.fpn[2][p * 256 + c] + S.noMemEmbed[c];
    }
    return 0;
}

static void conv2x2s2(int H, int W, int cin, int cout, const float *w, const float *b, const float *in, float *out) {
    int oH = H / 2, oW = W / 2;
    for (int oy = 0; oy < oH; oy++) {
        for (int ox = 0; ox < oW; ox++) {
            float *d = out + (oy * oW + ox) * cout;
            for (int oc = 0; oc < cout; oc++) {
                float acc = b[oc];
                const float *wo = w + oc * cin * 4;
                for (int ic = 0; ic < cin; ic++) {
                    for (int ky = 0; ky < 2; ky++) {
                        for (int kx = 0; kx < 2; kx++) {
                            acc += in[((oy * 2 + ky) * W + (ox * 2 + kx)) * cin + ic]
                                 * wo[ic * 4 + ky * 2 + kx];
                        }
                    }
                }
                d[oc] = acc;
            }
        }
    }
}

int sam_decode(int numPts, const float *coords, const float *labels,
               const float *maskIn, int hasMask, float *outMasks, float *outIou) {
    if (!S.ready) return -1;
    int P = numPts;
    if (P > 56) P = 56;
    int Sp = 6 + P + 1;

    static float tok[64 * 256];
    static float q[64 * 256], tmpQ[64 * 2048], tmpQ2[64 * 256];
    static float qp[64 * 256], kp[64 * 256], vp[64 * 256], ao[64 * 256];

    memcpy(tok, S.objScoreTok, 256 * 4);
    memcpy(tok + 256, S.iouTok, 256 * 4);
    memcpy(tok + 512, S.maskToks, 1024 * 4);
    for (int i = 0; i <= P; i++) {
        float *dst = tok + (6 + i) * 256;
        if (i == P) {
            memcpy(dst, S.notAPt, 256 * 4);
        } else {
            float xn = 2.0f * ((coords[i * 2] + 0.5f) / 1024.0f) - 1.0f;
            float yn = 2.0f * ((coords[i * 2 + 1] + 0.5f) / 1024.0f) - 1.0f;
            int lb = (int)labels[i];
            if (lb < 0 || lb > 3) lb = 0;
            const float *pe = S.ptEmbeds[lb];
            for (int j = 0; j < 128; j++) {
                float a = (xn * S.gauss[j] + yn * S.gauss[128 + j]) * TWO_PI_F;
                dst[j] = sinf(a) + pe[j];
                dst[128 + j] = cosf(a) + pe[128 + j];
            }
        }
    }

    // Use tmpA/tmpB/normBuf as decoder image buffers (already allocated & huge)
    float *keys = S.xBuf;      // [4096, 256]
    float *kpe  = S.normBuf;   // [4096, 256]
    float *imgK = S.tmpA;      // [4096, 128]
    float *imgV = S.tmpA + 4096 * 128;
    float *imgQ = S.tmpB;
    float *imgAO = S.tmpB + 4096 * 128;

    if (hasMask && maskIn) {
        conv2x2s2(256, 256, 1, 4, S.maskD0W, S.maskD0B, maskIn, S.tmpA);
        layer_norm(128 * 128, 4, S.tmpA, S.maskD1W, S.maskD1B, S.tmpB, 1e-6f);
        for (int i = 0; i < 128 * 128 * 4; i++) S.tmpB[i] = gelu_f(S.tmpB[i]);
        conv2x2s2(128, 128, 4, 16, S.maskD3W, S.maskD3B, S.tmpB, S.tmpA);
        layer_norm(64 * 64, 16, S.tmpA, S.maskD4W, S.maskD4B, S.tmpB, 1e-6f);
        for (int i = 0; i < 64 * 64 * 16; i++) S.tmpB[i] = gelu_f(S.tmpB[i]);
        gemm(4096, 256, 16, S.tmpB, S.maskD6W, S.maskD6B, keys, S.emb, EPI_RES);
    } else {
        for (int p = 0; p < 4096; p++) {
            for (int c = 0; c < 256; c++) keys[p * 256 + c] = S.emb[p * 256 + c] + S.noMask[c];
        }
    }

    memcpy(q, tok, (size_t)Sp * 256 * 4);

    for (int i = 0; i < 2; i++) {
        const TwBlockW *t = &S.tw[i];
        if (i == 0) {
            gemm(Sp, 256, 256, q, t->saQ, t->saQB, qp, NULL, EPI_NONE);
            gemm(Sp, 256, 256, q, t->saK, t->saKB, kp, NULL, EPI_NONE);
            gemm(Sp, 256, 256, q, t->saV, t->saVB, vp, NULL, EPI_NONE);
            flash_attn(Sp, Sp, 8, 32, 1, qp, kp, vp, ao, 256, 256, 256, 256);
            gemm(Sp, 256, 256, ao, t->saO, t->saOB, tmpQ2, NULL, EPI_NONE);
            layer_norm(Sp, 256, tmpQ2, t->n1W, t->n1B, q, 1e-5f);
        } else {
            for (int j = 0; j < Sp * 256; j++) tmpQ2[j] = q[j] + tok[j];
            gemm(Sp, 256, 256, tmpQ2, t->saQ, t->saQB, qp, NULL, EPI_NONE);
            gemm(Sp, 256, 256, tmpQ2, t->saK, t->saKB, kp, NULL, EPI_NONE);
            gemm(Sp, 256, 256, q, t->saV, t->saVB, vp, NULL, EPI_NONE);
            flash_attn(Sp, Sp, 8, 32, 1, qp, kp, vp, ao, 256, 256, 256, 256);
            gemm(Sp, 256, 256, ao, t->saO, t->saOB, q, q, EPI_RES);
            layer_norm(Sp, 256, q, t->n1W, t->n1B, q, 1e-5f);
        }

        for (int j = 0; j < Sp * 256; j++) tmpQ2[j] = q[j] + tok[j];
        for (int j = 0; j < 4096 * 256; j++) kpe[j] = keys[j] + S.densePE[j];
        gemm(Sp, 128, 256, tmpQ2, t->t2iQ, t->t2iQB, qp, NULL, EPI_NONE);
        gemm(4096, 128, 256, kpe, t->t2iK, t->t2iKB, imgK, NULL, EPI_NONE);
        gemm(4096, 128, 256, keys, t->t2iV, t->t2iVB, imgV, NULL, EPI_NONE);
        flash_attn(Sp, 4096, 8, 16, 1, qp, imgK, imgV, ao, 128, 128, 128, 128);
        gemm(Sp, 256, 128, ao, t->t2iO, t->t2iOB, q, q, EPI_RES);
        layer_norm(Sp, 256, q, t->n2W, t->n2B, q, 1e-5f);

        gemm(Sp, 2048, 256, q, t->mlp0, t->mlp0B, tmpQ, NULL, EPI_RELU);
        gemm(Sp, 256, 2048, tmpQ, t->mlp1, t->mlp1B, q, q, EPI_RES);
        layer_norm(Sp, 256, q, t->n3W, t->n3B, q, 1e-5f);

        for (int j = 0; j < Sp * 256; j++) tmpQ2[j] = q[j] + tok[j];
        gemm(4096, 128, 256, kpe, t->i2tQ, t->i2tQB, imgQ, NULL, EPI_NONE);
        gemm(Sp, 128, 256, tmpQ2, t->i2tK, t->i2tKB, kp, NULL, EPI_NONE);
        gemm(Sp, 128, 256, q, t->i2tV, t->i2tVB, vp, NULL, EPI_NONE);
        flash_attn(4096, Sp, 8, 16, 1, imgQ, kp, vp, imgAO, 128, 128, 128, 128);
        gemm(4096, 256, 128, imgAO, t->i2tO, t->i2tOB, keys, keys, EPI_RES);
        layer_norm(4096, 256, keys, t->n4W, t->n4B, keys, 1e-5f);
    }

    for (int j = 0; j < Sp * 256; j++) tmpQ2[j] = q[j] + tok[j];
    for (int j = 0; j < 4096 * 256; j++) kpe[j] = keys[j] + S.densePE[j];
    gemm(Sp, 128, 256, tmpQ2, S.finQ, S.finQB, qp, NULL, EPI_NONE);
    gemm(4096, 128, 256, kpe, S.finK, S.finKB, imgK, NULL, EPI_NONE);
    gemm(4096, 128, 256, keys, S.finV, S.finVB, imgV, NULL, EPI_NONE);
    flash_attn(Sp, 4096, 8, 16, 1, qp, imgK, imgV, ao, 128, 128, 128, 128);
    gemm(Sp, 256, 128, ao, S.finO, S.finOB, q, q, EPI_RES);
    layer_norm(Sp, 256, q, S.normFinalW, S.normFinalB, q, 1e-5f);

    // Upscaling: dc1 + hr1 -> LN -> GELU -> dc2 + hr0 -> GELU
    float *up1 = S.tmpA;     // [4096, 256]
    float *up1Out = S.tmpB;  // [16384, 64]
    gemm(4096, 256, 256, keys, S.dc1W, NULL, up1, NULL, EPI_NONE);
    for (int iy = 0; iy < 64; iy++) {
        for (int ix = 0; ix < 64; ix++) {
            const float *src = up1 + (iy * 64 + ix) * 256;
            for (int ky = 0; ky < 2; ky++) {
                for (int kx = 0; kx < 2; kx++) {
                    int oy = iy * 2 + ky, ox = ix * 2 + kx;
                    float *d = up1Out + (oy * 128 + ox) * 64;
                    const float *h = S.hr1 + (oy * 128 + ox) * 64;
                    const float *p = src + (ky * 2 + kx) * 64;
                    for (int c = 0; c < 64; c++) d[c] = p[c] + S.dc1B[c] + h[c];
                }
            }
        }
    }
    layer_norm(128 * 128, 64, up1Out, S.dc1LnW, S.dc1LnB, up1Out, 1e-6f);
    for (int i = 0; i < 128 * 128 * 64; i++) up1Out[i] = gelu_f(up1Out[i]);

    float *up2 = S.tmpA;     // [16384, 128]
    float *feat = S.tmpB;    // [65536, 32] (reuse tmpB after copying dc2 out! Safe because up1Out = 16384*64=1.05M, feat=2.1M — wait: use normBuf for feat!)
    feat = S.normBuf;
    gemm(16384, 128, 64, up1Out, S.dc2W, NULL, up2, NULL, EPI_NONE);
    for (int iy = 0; iy < 128; iy++) {
        for (int ix = 0; ix < 128; ix++) {
            const float *src = up2 + (iy * 128 + ix) * 128;
            for (int ky = 0; ky < 2; ky++) {
                for (int kx = 0; kx < 2; kx++) {
                    int oy = iy * 2 + ky, ox = ix * 2 + kx;
                    float *d = feat + (oy * 256 + ox) * 32;
                    const float *h = S.hr0 + (oy * 256 + ox) * 32;
                    const float *p = src + (ky * 2 + kx) * 32;
                    for (int c = 0; c < 32; c++) d[c] = gelu_f(p[c] + S.dc2B[c] + h[c]);
                }
            }
        }
    }

    // Hypernetworks (rows 2..5 -> only need 1..3 for multimask_output=True)
    float hyper[3][32];
    for (int i = 0; i < 3; i++) {
        int hi = i + 1;
        gemm(1, 256, 256, q + (2 + hi) * 256, S.hyperW[hi][0], S.hyperB[hi][0], tmpQ, NULL, EPI_RELU);
        gemm(1, 256, 256, tmpQ, S.hyperW[hi][1], S.hyperB[hi][1], tmpQ2, NULL, EPI_RELU);
        gemm(1, 32, 256, tmpQ2, S.hyperW[hi][2], S.hyperB[hi][2], hyper[i], NULL, EPI_NONE);
    }

    // Mask dot product [3, 32] x [65536, 32]^T clamped [-32, 32]
    for (int m = 0; m < 3; m++) {
        const float *hm = hyper[m];
        float *om = outMasks + m * 65536;
        for (int p = 0; p < 65536; p++) {
            const float *fp = feat + p * 32;
            float s = 0.0f;
            for (int c = 0; c < 32; c++) s += hm[c] * fp[c];
            if (s < -32.0f) s = -32.0f;
            if (s > 32.0f) s = 32.0f;
            om[p] = s;
        }
    }

    // IoU prediction head (row 1 -> sigmoid -> slice [1..3])
    float iouRaw[4];
    gemm(1, 256, 256, q + 256, S.iouW[0], S.iouB[0], tmpQ, NULL, EPI_RELU);
    gemm(1, 256, 256, tmpQ, S.iouW[1], S.iouB[1], tmpQ2, NULL, EPI_RELU);
    gemm(1, 4, 256, tmpQ2, S.iouW[2], S.iouB[2], iouRaw, NULL, EPI_NONE);
    for (int i = 0; i < 3; i++) outIou[i] = 1.0f / (1.0f + expf(-iouRaw[i + 1]));
    return 0;
}
