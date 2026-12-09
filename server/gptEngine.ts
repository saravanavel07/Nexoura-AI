import { NexoraTokenizer, SerializedTokenizer } from './tokenizer.ts';

export interface GPTConfig {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  blockSize: number;
}

export interface LoraAdapter {
  wqA: Float64Array; // [dModel, rank]
  wqB: Float64Array; // [rank, dModel]
  wvA: Float64Array; // [dModel, rank]
  wvB: Float64Array; // [rank, dModel]
  rank: number;
  alpha: number;
}

export interface TransformerBlockWeights {
  ln1Gamma: Float64Array;
  ln1Beta: Float64Array;
  wq: Float64Array; // [dModel, dModel]
  wk: Float64Array; // [dModel, dModel]
  wv: Float64Array; // [dModel, dModel]
  wo: Float64Array; // [dModel, dModel]
  ln2Gamma: Float64Array;
  ln2Beta: Float64Array;
  fc1W: Float64Array; // [dModel, 4*dModel]
  fc1B: Float64Array; // [4*dModel]
  fc2W: Float64Array; // [4*dModel, dModel]
  fc2B: Float64Array; // [dModel]
  lora?: LoraAdapter;
}

export interface QuantizedTensor {
  q: number[];
  scale: number;
  bits: 8 | 4;
}

export interface SerializedCheckpoint {
  version: number;
  config: GPTConfig;
  tokenizer: SerializedTokenizer;
  quantized?: {
    bits: 8 | 4;
  };
  weights: {
    wte: number[] | QuantizedTensor;
    wpe: number[] | QuantizedTensor;
    lnFGamma: number[];
    lnFBeta: number[];
    lmHead: number[] | QuantizedTensor;
    lmBias: number[];
    blocks: Array<{
      ln1Gamma: number[];
      ln1Beta: number[];
      wq: number[] | QuantizedTensor;
      wk: number[] | QuantizedTensor;
      wv: number[] | QuantizedTensor;
      wo: number[] | QuantizedTensor;
      ln2Gamma: number[];
      ln2Beta: number[];
      fc1W: number[] | QuantizedTensor;
      fc1B: number[];
      fc2W: number[] | QuantizedTensor;
      fc2B: number[];
      lora?: {
        wqA: number[];
        wqB: number[];
        wvA: number[];
        wvB: number[];
        rank: number;
        alpha: number;
      };
    }>;
  };
}

function seededGaussian(seedRef: { s: number }, std = 0.02): number {
  // Deterministic Box-Muller PRNG for reproducible weight init
  const nextRand = () => {
    seedRef.s = (seedRef.s * 1664525 + 1013904223) >>> 0;
    return Math.max(1e-7, seedRef.s / 4294967296);
  };
  const u1 = nextRand();
  const u2 = nextRand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
}

function initTensor(len: number, std: number, seedRef: { s: number }): Float64Array {
  const arr = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    arr[i] = seededGaussian(seedRef, std);
  }
  return arr;
}

function onesTensor(len: number): Float64Array {
  const arr = new Float64Array(len);
  arr.fill(1.0);
  return arr;
}

export function quantizeFloatArray(arr: Float64Array, bits: 8 | 4): QuantizedTensor {
  let maxAbs = 0;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const qMax = bits === 8 ? 127 : 7;
  const scale = maxAbs > 1e-8 ? maxAbs / qMax : 1e-8;
  const q = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const val = Math.round(arr[i] / scale);
    q[i] = Math.max(-qMax, Math.min(qMax, val));
  }
  return { q, scale, bits };
}

export function dequantizeTensor(input: number[] | QuantizedTensor): Float64Array {
  if (Array.isArray(input)) {
    return Float64Array.from(input);
  }
  const out = new Float64Array(input.q.length);
  for (let i = 0; i < input.q.length; i++) {
    out[i] = input.q[i] * input.scale;
  }
  return out;
}

function gelu(x: number): number {
  const c = 0.7978845608028654; // sqrt(2 / pi)
  const inner = c * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(inner));
}

function geluGrad(x: number): number {
  const c = 0.7978845608028654;
  const x3 = x * x * x;
  const inner = c * (x + 0.044715 * x3);
  const th = Math.tanh(inner);
  const sech2 = 1 - th * th;
  const dInner = c * (1 + 3 * 0.044715 * x * x);
  return 0.5 * (1 + th) + 0.5 * x * sech2 * dInner;
}

export class GPTModel {
  public config: GPTConfig;
  public wte: Float64Array;
  public wpe: Float64Array;
  public lnFGamma: Float64Array;
  public lnFBeta: Float64Array;
  public lmHead: Float64Array;
  public lmBias: Float64Array;
  public blocks: TransformerBlockWeights[];

  constructor(config: GPTConfig, seed = 42) {
    if (config.dModel % config.nHeads !== 0) {
      throw new Error(`Embedding size (${config.dModel}) must be divisible by attention heads (${config.nHeads}).`);
    }
    this.config = { ...config };
    const seedRef = { s: seed >>> 0 };
    const { vocabSize, dModel, nLayers, blockSize } = config;
    const ffnDim = dModel * 4;
    const scale = 0.02;
    const residualScale = 0.02 / Math.sqrt(2 * Math.max(1, nLayers));

    this.wte = initTensor(vocabSize * dModel, scale, seedRef);
    this.wpe = initTensor(blockSize * dModel, scale, seedRef);
    this.lnFGamma = onesTensor(dModel);
    this.lnFBeta = new Float64Array(dModel);
    this.lmHead = initTensor(dModel * vocabSize, scale, seedRef);
    this.lmBias = new Float64Array(vocabSize);

    this.blocks = [];
    for (let l = 0; l < nLayers; l++) {
      this.blocks.push({
        ln1Gamma: onesTensor(dModel),
        ln1Beta: new Float64Array(dModel),
        wq: initTensor(dModel * dModel, scale, seedRef),
        wk: initTensor(dModel * dModel, scale, seedRef),
        wv: initTensor(dModel * dModel, scale, seedRef),
        wo: initTensor(dModel * dModel, residualScale, seedRef),
        ln2Gamma: onesTensor(dModel),
        ln2Beta: new Float64Array(dModel),
        fc1W: initTensor(dModel * ffnDim, scale, seedRef),
        fc1B: new Float64Array(ffnDim),
        fc2W: initTensor(ffnDim * dModel, residualScale, seedRef),
        fc2B: new Float64Array(dModel),
      });
    }
  }

  public countParameters(): number {
    let total =
      this.wte.length +
      this.wpe.length +
      this.lnFGamma.length +
      this.lnFBeta.length +
      this.lmHead.length +
      this.lmBias.length;
    for (const b of this.blocks) {
      total +=
        b.ln1Gamma.length +
        b.ln1Beta.length +
        b.wq.length +
        b.wk.length +
        b.wv.length +
        b.wo.length +
        b.ln2Gamma.length +
        b.ln2Beta.length +
        b.fc1W.length +
        b.fc1B.length +
        b.fc2W.length +
        b.fc2B.length;
      if (b.lora) {
        total += b.lora.wqA.length + b.lora.wqB.length + b.lora.wvA.length + b.lora.wvB.length;
      }
    }
    return total;
  }

  public attachLoraAdapters(rank = 4, alpha = 8, seed = 1337): void {
    const seedRef = { s: seed >>> 0 };
    const { dModel } = this.config;
    for (const b of this.blocks) {
      b.lora = {
        wqA: initTensor(dModel * rank, 0.02, seedRef),
        wqB: new Float64Array(rank * dModel), // zero-init B so initial adapter delta is 0
        wvA: initTensor(dModel * rank, 0.02, seedRef),
        wvB: new Float64Array(rank * dModel),
        rank,
        alpha,
      };
    }
  }

  public serialize(tokenizer: SerializedTokenizer, quantBits?: 8 | 4): SerializedCheckpoint {
    const maybeQuant = (arr: Float64Array) =>
      quantBits ? quantizeFloatArray(arr, quantBits) : Array.from(arr);

    return {
      version: 1,
      config: this.config,
      tokenizer,
      quantized: quantBits ? { bits: quantBits } : undefined,
      weights: {
        wte: maybeQuant(this.wte),
        wpe: maybeQuant(this.wpe),
        lnFGamma: Array.from(this.lnFGamma),
        lnFBeta: Array.from(this.lnFBeta),
        lmHead: maybeQuant(this.lmHead),
        lmBias: Array.from(this.lmBias),
        blocks: this.blocks.map((b) => ({
          ln1Gamma: Array.from(b.ln1Gamma),
          ln1Beta: Array.from(b.ln1Beta),
          wq: maybeQuant(b.wq),
          wk: maybeQuant(b.wk),
          wv: maybeQuant(b.wv),
          wo: maybeQuant(b.wo),
          ln2Gamma: Array.from(b.ln2Gamma),
          ln2Beta: Array.from(b.ln2Beta),
          fc1W: maybeQuant(b.fc1W),
          fc1B: Array.from(b.fc1B),
          fc2W: maybeQuant(b.fc2W),
          fc2B: Array.from(b.fc2B),
          lora: b.lora
            ? {
                wqA: Array.from(b.lora.wqA),
                wqB: Array.from(b.lora.wqB),
                wvA: Array.from(b.lora.wvA),
                wvB: Array.from(b.lora.wvB),
                rank: b.lora.rank,
                alpha: b.lora.alpha,
              }
            : undefined,
        })),
      },
    };
  }

  public static deserialize(ckpt: SerializedCheckpoint): { model: GPTModel; tokenizer: NexoraTokenizer } {
    const model = new GPTModel(ckpt.config);
    model.wte = dequantizeTensor(ckpt.weights.wte);
    model.wpe = dequantizeTensor(ckpt.weights.wpe);
    model.lnFGamma = Float64Array.from(ckpt.weights.lnFGamma);
    model.lnFBeta = Float64Array.from(ckpt.weights.lnFBeta);
    model.lmHead = dequantizeTensor(ckpt.weights.lmHead);
    model.lmBias = Float64Array.from(ckpt.weights.lmBias);
    model.blocks = ckpt.weights.blocks.map((b) => ({
      ln1Gamma: Float64Array.from(b.ln1Gamma),
      ln1Beta: Float64Array.from(b.ln1Beta),
      wq: dequantizeTensor(b.wq),
      wk: dequantizeTensor(b.wk),
      wv: dequantizeTensor(b.wv),
      wo: dequantizeTensor(b.wo),
      ln2Gamma: Float64Array.from(b.ln2Gamma),
      ln2Beta: Float64Array.from(b.ln2Beta),
      fc1W: dequantizeTensor(b.fc1W),
      fc1B: Float64Array.from(b.fc1B),
      fc2W: dequantizeTensor(b.fc2W),
      fc2B: Float64Array.from(b.fc2B),
      lora: b.lora
        ? {
            wqA: Float64Array.from(b.lora.wqA),
            wqB: Float64Array.from(b.lora.wqB),
            wvA: Float64Array.from(b.lora.wvA),
            wvB: Float64Array.from(b.lora.wvB),
            rank: b.lora.rank,
            alpha: b.lora.alpha,
          }
        : undefined,
    }));
    const tokenizer = new NexoraTokenizer(ckpt.tokenizer);
    return { model, tokenizer };
  }

  // Forward pass for a single sequence of token IDs [T], T <= blockSize
  // Returns logits [T * vocabSize] and optional cached activations for backprop
  public forward(tokens: number[], cacheActivations = false): {
    logits: Float64Array;
    cache?: ForwardCache;
  } {
    const T = tokens.length;
    const { dModel, nHeads, vocabSize, blockSize } = this.config;
    if (T > blockSize || T === 0) {
      throw new Error(`Sequence length ${T} must be between 1 and blockSize ${blockSize}.`);
    }
    const dHead = dModel / nHeads;
    const ffnDim = dModel * 4;

    // 1. Embeddings: wte[tok] + wpe[pos]
    let x = new Float64Array(T * dModel);
    for (let t = 0; t < T; t++) {
      const tok = Math.max(0, Math.min(vocabSize - 1, tokens[t]));
      const tokOff = tok * dModel;
      const posOff = t * dModel;
      const outOff = t * dModel;
      for (let c = 0; c < dModel; c++) {
        x[outOff + c] = this.wte[tokOff + c] + this.wpe[posOff + c];
      }
    }

    const blockCaches: BlockCache[] = [];

    // 2. Transformer Decoder Blocks
    for (let l = 0; l < this.blocks.length; l++) {
      const b = this.blocks[l];
      const xIn = x;

      // LayerNorm 1
      const ln1 = layerNormForward(xIn, T, dModel, b.ln1Gamma, b.ln1Beta);

      // Q, K, V projections (+ optional LoRA delta on Q and V)
      const q = matmul2D(ln1.out, T, dModel, b.wq, dModel);
      const k = matmul2D(ln1.out, T, dModel, b.wk, dModel);
      const v = matmul2D(ln1.out, T, dModel, b.wv, dModel);

      let qLoraH: Float64Array | undefined;
      let vLoraH: Float64Array | undefined;
      if (b.lora) {
        const loraScale = b.lora.alpha / b.lora.rank;
        qLoraH = matmul2D(ln1.out, T, dModel, b.lora.wqA, b.lora.rank);
        const qDelta = matmul2D(qLoraH, T, b.lora.rank, b.lora.wqB, dModel);
        vLoraH = matmul2D(ln1.out, T, dModel, b.lora.wvA, b.lora.rank);
        const vDelta = matmul2D(vLoraH, T, b.lora.rank, b.lora.wvB, dModel);
        for (let i = 0; i < q.length; i++) {
          q[i] += qDelta[i] * loraScale;
          v[i] += vDelta[i] * loraScale;
        }
      }

      // Causal Multi-Head Self-Attention
      const attnProbs = new Float64Array(nHeads * T * T);
      const attnOut = new Float64Array(T * dModel);
      const invSqrtD = 1 / Math.sqrt(dHead);

      for (let h = 0; h < nHeads; h++) {
        const hOff = h * dHead;
        for (let i = 0; i < T; i++) {
          // Compute attention scores for position i over j <= i (causal mask)
          let maxScore = -Infinity;
          const scores = new Float64Array(i + 1);
          for (let j = 0; j <= i; j++) {
            let dot = 0;
            for (let d = 0; d < dHead; d++) {
              dot += q[i * dModel + hOff + d] * k[j * dModel + hOff + d];
            }
            const s = dot * invSqrtD;
            scores[j] = s;
            if (s > maxScore) maxScore = s;
          }
          let sumExp = 0;
          for (let j = 0; j <= i; j++) {
            const e = Math.exp(scores[j] - maxScore);
            scores[j] = e;
            sumExp += e;
          }
          const probBase = (h * T + i) * T;
          for (let j = 0; j <= i; j++) {
            const p = scores[j] / sumExp;
            attnProbs[probBase + j] = p;
            for (let d = 0; d < dHead; d++) {
              attnOut[i * dModel + hOff + d] += p * v[j * dModel + hOff + d];
            }
          }
        }
      }

      // Output projection + Residual 1
      const projOut = matmul2D(attnOut, T, dModel, b.wo, dModel);
      const xMid = new Float64Array(T * dModel);
      for (let i = 0; i < xMid.length; i++) {
        xMid[i] = xIn[i] + projOut[i];
      }

      // LayerNorm 2
      const ln2 = layerNormForward(xMid, T, dModel, b.ln2Gamma, b.ln2Beta);

      // Feed-Forward Network: fc1 -> GELU -> fc2
      const fc1Pre = matmul2D(ln2.out, T, dModel, b.fc1W, ffnDim, b.fc1B);
      const fc1Act = new Float64Array(fc1Pre.length);
      for (let i = 0; i < fc1Pre.length; i++) {
        fc1Act[i] = gelu(fc1Pre[i]);
      }
      const mlpOut = matmul2D(fc1Act, T, ffnDim, b.fc2W, dModel, b.fc2B);

      // Residual 2
      const xOut = new Float64Array(T * dModel);
      for (let i = 0; i < xOut.length; i++) {
        xOut[i] = xMid[i] + mlpOut[i];
      }

      if (cacheActivations) {
        blockCaches.push({
          xIn,
          ln1,
          q,
          k,
          v,
          qLoraH,
          vLoraH,
          attnProbs,
          attnOut,
          xMid,
          ln2,
          fc1Pre,
          fc1Act,
        });
      }
      x = xOut;
    }

    // 3. Final LayerNorm + LM Head
    const lnF = layerNormForward(x, T, dModel, this.lnFGamma, this.lnFBeta);
    const logits = matmul2D(lnF.out, T, dModel, this.lmHead, vocabSize, this.lmBias);

    if (!cacheActivations) {
      return { logits };
    }
    return {
      logits,
      cache: {
        tokens,
        xFinalPreLn: x,
        lnF,
        blockCaches,
      },
    };
  }

  public computeLoss(tokens: number[], targets: number[]): number {
    const T = tokens.length;
    const { vocabSize } = this.config;
    const { logits } = this.forward(tokens, false);
    let totalLoss = 0;
    for (let t = 0; t < T; t++) {
      const off = t * vocabSize;
      let maxL = -Infinity;
      for (let v = 0; v < vocabSize; v++) {
        if (logits[off + v] > maxL) maxL = logits[off + v];
      }
      let sumExp = 0;
      for (let v = 0; v < vocabSize; v++) {
        sumExp += Math.exp(logits[off + v] - maxL);
      }
      const target = Math.max(0, Math.min(vocabSize - 1, targets[t]));
      const logProb = logits[off + target] - maxL - Math.log(sumExp);
      totalLoss -= logProb;
    }
    return totalLoss / T;
  }

  public generate(
    tokenizer: NexoraTokenizer,
    prompt: string,
    maxNewTokens: number = 48,
    temperature: number = 0.8,
    topK: number = 12
  ): { text: string; generatedPart: string; tokensGenerated: number; latencyMs: number } {
    const start = performance.now();
    const { blockSize, vocabSize } = this.config;
    let ids = tokenizer.encode(prompt);
    if (ids.length === 0) {
      ids = [Math.min(2, vocabSize - 1)];
    }

    const generatedIds: number[] = [];
    const safeTemp = Math.max(0.05, temperature);

    for (let step = 0; step < maxNewTokens; step++) {
      const context = ids.slice(-blockSize);
      const { logits } = this.forward(context, false);
      const lastOff = (context.length - 1) * vocabSize;

      // Top-K filtering + temperature scaling
      const pairs: Array<{ id: number; val: number }> = [];
      for (let v = 0; v < vocabSize; v++) {
        // Avoid sampling <pad> (1) or <unk> (0) when possible
        const penalty = v <= 1 ? -1e6 : 0;
        pairs.push({ id: v, val: logits[lastOff + v] / safeTemp + penalty });
      }
      pairs.sort((a, b) => b.val - a.val);
      const candidates = pairs.slice(0, Math.max(1, Math.min(topK, pairs.length)));

      const maxVal = candidates[0].val;
      let sumExp = 0;
      const probs = candidates.map((c) => {
        const p = Math.exp(c.val - maxVal);
        sumExp += p;
        return p;
      });

      const r = Math.random() * sumExp;
      let acc = 0;
      let chosen = candidates[0].id;
      for (let i = 0; i < candidates.length; i++) {
        acc += probs[i];
        if (r <= acc) {
          chosen = candidates[i].id;
          break;
        }
      }

      ids.push(chosen);
      generatedIds.push(chosen);
    }

    const latencyMs = performance.now() - start;
    const generatedPart = tokenizer.decode(generatedIds);
    return {
      text: prompt + generatedPart,
      generatedPart,
      tokensGenerated: generatedIds.length,
      latencyMs,
    };
  }
}

interface LNCache {
  out: Float64Array;
  xHat: Float64Array;
  invStd: Float64Array;
}

interface BlockCache {
  xIn: Float64Array;
  ln1: LNCache;
  q: Float64Array;
  k: Float64Array;
  v: Float64Array;
  qLoraH?: Float64Array;
  vLoraH?: Float64Array;
  attnProbs: Float64Array;
  attnOut: Float64Array;
  xMid: Float64Array;
  ln2: LNCache;
  fc1Pre: Float64Array;
  fc1Act: Float64Array;
}

interface ForwardCache {
  tokens: number[];
  xFinalPreLn: Float64Array;
  lnF: LNCache;
  blockCaches: BlockCache[];
}

function layerNormForward(
  x: Float64Array,
  T: number,
  C: number,
  gamma: Float64Array,
  beta: Float64Array
): LNCache {
  const out = new Float64Array(T * C);
  const xHat = new Float64Array(T * C);
  const invStd = new Float64Array(T);
  const eps = 1e-5;

  for (let t = 0; t < T; t++) {
    const off = t * C;
    let mean = 0;
    for (let c = 0; c < C; c++) mean += x[off + c];
    mean /= C;

    let varSum = 0;
    for (let c = 0; c < C; c++) {
      const diff = x[off + c] - mean;
      varSum += diff * diff;
    }
    const istd = 1 / Math.sqrt(varSum / C + eps);
    invStd[t] = istd;

    for (let c = 0; c < C; c++) {
      const nh = (x[off + c] - mean) * istd;
      xHat[off + c] = nh;
      out[off + c] = nh * gamma[c] + beta[c];
    }
  }

  return { out, xHat, invStd };
}

function layerNormBackward(
  dOut: Float64Array,
  cache: LNCache,
  T: number,
  C: number,
  gamma: Float64Array,
  dGamma: Float64Array,
  dBeta: Float64Array
): Float64Array {
  const dX = new Float64Array(T * C);
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let sumDxHat = 0;
    let sumDxHatXHat = 0;
    for (let c = 0; c < C; c++) {
      const dy = dOut[off + c];
      const xh = cache.xHat[off + c];
      dGamma[c] += dy * xh;
      dBeta[c] += dy;
      const dxh = dy * gamma[c];
      sumDxHat += dxh;
      sumDxHatXHat += dxh * xh;
    }
    const istd = cache.invStd[t];
    for (let c = 0; c < C; c++) {
      const dxh = dOut[off + c] * gamma[c];
      const xh = cache.xHat[off + c];
      dX[off + c] = (istd / C) * (C * dxh - sumDxHat - xh * sumDxHatXHat);
    }
  }
  return dX;
}

// Y[M, N] = X[M, K] @ W[K, N] (+ bias[N])
function matmul2D(
  X: Float64Array,
  M: number,
  K: number,
  W: Float64Array,
  N: number,
  bias?: Float64Array
): Float64Array {
  const Y = new Float64Array(M * N);
  for (let m = 0; m < M; m++) {
    const xOff = m * K;
    const yOff = m * N;
    if (bias) {
      for (let n = 0; n < N; n++) Y[yOff + n] = bias[n];
    }
    for (let k = 0; k < K; k++) {
      const xVal = X[xOff + k];
      const wOff = k * N;
      for (let n = 0; n < N; n++) {
        Y[yOff + n] += xVal * W[wOff + n];
      }
    }
  }
  return Y;
}

// Accumulates gradients for Y = X @ W (+ bias): returns dX[M, K] and adds into dW[K, N], dB[N]
function matmulBackward(
  dY: Float64Array,
  X: Float64Array,
  W: Float64Array,
  M: number,
  K: number,
  N: number,
  dW: Float64Array,
  dB?: Float64Array
): Float64Array {
  const dX = new Float64Array(M * K);
  for (let m = 0; m < M; m++) {
    const xOff = m * K;
    const yOff = m * N;
    if (dB) {
      for (let n = 0; n < N; n++) dB[n] += dY[yOff + n];
    }
    for (let k = 0; k < K; k++) {
      const xVal = X[xOff + k];
      const wOff = k * N;
      let acc = 0;
      for (let n = 0; n < N; n++) {
        const dy = dY[yOff + n];
        dW[wOff + n] += xVal * dy;
        acc += dy * W[wOff + n];
      }
      dX[xOff + k] = acc;
    }
  }
  return dX;
}

export class AdamWTrainer {
  private model: GPTModel;
  private lr: number;
  private weightDecay: number;
  private loraOnly: boolean;
  private stepCount = 0;
  private mMap = new Map<Float64Array, Float64Array>();
  private vMap = new Map<Float64Array, Float64Array>();

  constructor(model: GPTModel, lr = 0.005, weightDecay = 0.01, loraOnly = false) {
    this.model = model;
    this.lr = lr;
    this.weightDecay = weightDecay;
    this.loraOnly = loraOnly;
  }

  private getParamsAndGrads(): Array<{ param: Float64Array; grad: Float64Array; trainable: boolean }> {
    const entries: Array<{ param: Float64Array; grad: Float64Array; trainable: boolean }> = [];
    const add = (param: Float64Array, trainable: boolean) => {
      entries.push({ param, grad: new Float64Array(param.length), trainable });
    };

    add(this.model.wte, !this.loraOnly);
    add(this.model.wpe, !this.loraOnly);
    add(this.model.lnFGamma, !this.loraOnly);
    add(this.model.lnFBeta, !this.loraOnly);
    add(this.model.lmHead, true); // Always adapt output head or full weights
    add(this.model.lmBias, true);

    for (const b of this.model.blocks) {
      add(b.ln1Gamma, !this.loraOnly);
      add(b.ln1Beta, !this.loraOnly);
      add(b.wq, !this.loraOnly);
      add(b.wk, !this.loraOnly);
      add(b.wv, !this.loraOnly);
      add(b.wo, !this.loraOnly);
      add(b.ln2Gamma, !this.loraOnly);
      add(b.ln2Beta, !this.loraOnly);
      add(b.fc1W, !this.loraOnly);
      add(b.fc1B, !this.loraOnly);
      add(b.fc2W, !this.loraOnly);
      add(b.fc2B, !this.loraOnly);
      if (b.lora) {
        add(b.lora.wqA, true);
        add(b.lora.wqB, true);
        add(b.lora.wvA, true);
        add(b.lora.wvB, true);
      }
    }
    return entries;
  }

  public trainBatch(
    batch: Array<{ tokens: number[]; targets: number[] }>,
    teacherModel?: GPTModel
  ): { loss: number } {
    const { dModel, nHeads, vocabSize } = this.model.config;
    const dHead = dModel / nHeads;
    const ffnDim = dModel * 4;
    const invSqrtD = 1 / Math.sqrt(dHead);

    // Zero gradient accumulators matching model structure
    const gWte = new Float64Array(this.model.wte.length);
    const gWpe = new Float64Array(this.model.wpe.length);
    const gLnFGamma = new Float64Array(this.model.lnFGamma.length);
    const gLnFBeta = new Float64Array(this.model.lnFBeta.length);
    const gLmHead = new Float64Array(this.model.lmHead.length);
    const gLmBias = new Float64Array(this.model.lmBias.length);

    const gBlocks = this.model.blocks.map((b) => ({
      ln1Gamma: new Float64Array(b.ln1Gamma.length),
      ln1Beta: new Float64Array(b.ln1Beta.length),
      wq: new Float64Array(b.wq.length),
      wk: new Float64Array(b.wk.length),
      wv: new Float64Array(b.wv.length),
      wo: new Float64Array(b.wo.length),
      ln2Gamma: new Float64Array(b.ln2Gamma.length),
      ln2Beta: new Float64Array(b.ln2Beta.length),
      fc1W: new Float64Array(b.fc1W.length),
      fc1B: new Float64Array(b.fc1B.length),
      fc2W: new Float64Array(b.fc2W.length),
      fc2B: new Float64Array(b.fc2B.length),
      lora: b.lora
        ? {
            wqA: new Float64Array(b.lora.wqA.length),
            wqB: new Float64Array(b.lora.wqB.length),
            wvA: new Float64Array(b.lora.wvA.length),
            wvB: new Float64Array(b.lora.wvB.length),
          }
        : undefined,
    }));

    let batchLoss = 0;
    const B = Math.max(1, batch.length);

    for (const sample of batch) {
      const T = sample.tokens.length;
      const { logits, cache } = this.model.forward(sample.tokens, true);
      if (!cache) continue;

      let teacherProbs: Float64Array | null = null;
      if (teacherModel) {
        const tRes = teacherModel.forward(sample.tokens, false);
        teacherProbs = new Float64Array(tRes.logits.length);
        const temp = 2.0;
        for (let t = 0; t < T; t++) {
          const off = t * vocabSize;
          let maxL = -Infinity;
          for (let v = 0; v < vocabSize; v++) {
            const val = tRes.logits[off + v] / temp;
            if (val > maxL) maxL = val;
          }
          let sumE = 0;
          for (let v = 0; v < vocabSize; v++) {
            const e = Math.exp(tRes.logits[off + v] / temp - maxL);
            teacherProbs[off + v] = e;
            sumE += e;
          }
          for (let v = 0; v < vocabSize; v++) {
            teacherProbs[off + v] /= sumE;
          }
        }
      }

      // Cross-entropy (+ optional KL distillation) gradient on logits
      const dLogits = new Float64Array(T * vocabSize);
      let sampleLoss = 0;
      const invBT = 1 / (B * T);

      for (let t = 0; t < T; t++) {
        const off = t * vocabSize;
        let maxL = -Infinity;
        for (let v = 0; v < vocabSize; v++) {
          if (logits[off + v] > maxL) maxL = logits[off + v];
        }
        let sumExp = 0;
        for (let v = 0; v < vocabSize; v++) {
          sumExp += Math.exp(logits[off + v] - maxL);
        }
        const target = Math.max(0, Math.min(vocabSize - 1, sample.targets[t]));
        sampleLoss -= logits[off + target] - maxL - Math.log(sumExp);

        for (let v = 0; v < vocabSize; v++) {
          const p = Math.exp(logits[off + v] - maxL) / sumExp;
          let grad = p - (v === target ? 1 : 0);
          if (teacherProbs) {
            const tp = teacherProbs[off + v];
            grad = 0.5 * grad + 0.5 * (p - tp);
          }
          dLogits[off + v] = grad * invBT;
        }
      }
      batchLoss += sampleLoss / T;

      // Backward through LM Head + Final LayerNorm
      const dLnFOut = matmulBackward(
        dLogits,
        cache.lnF.out,
        this.model.lmHead,
        T,
        dModel,
        vocabSize,
        gLmHead,
        gLmBias
      );
      let dX = layerNormBackward(
        dLnFOut,
        cache.lnF,
        T,
        dModel,
        this.model.lnFGamma,
        gLnFGamma,
        gLnFBeta
      );

      // Backward through Transformer blocks in reverse
      for (let l = this.model.blocks.length - 1; l >= 0; l--) {
        const b = this.model.blocks[l];
        const gb = gBlocks[l];
        const bc = cache.blockCaches[l];

        // Residual 2: xOut = xMid + mlpOut => dXMid = dX, dMlpOut = dX
        const dFc1Act = matmulBackward(dX, bc.fc1Act, b.fc2W, T, ffnDim, dModel, gb.fc2W, gb.fc2B);
        const dFc1Pre = new Float64Array(dFc1Act.length);
        for (let i = 0; i < dFc1Pre.length; i++) {
          dFc1Pre[i] = dFc1Act[i] * geluGrad(bc.fc1Pre[i]);
        }
        const dLn2Out = matmulBackward(dFc1Pre, bc.ln2.out, b.fc1W, T, dModel, ffnDim, gb.fc1W, gb.fc1B);
        const dXMidFromLn2 = layerNormBackward(dLn2Out, bc.ln2, T, dModel, b.ln2Gamma, gb.ln2Gamma, gb.ln2Beta);

        const dXMid = new Float64Array(T * dModel);
        for (let i = 0; i < dXMid.length; i++) {
          dXMid[i] = dX[i] + dXMidFromLn2[i];
        }

        // Residual 1: xMid = xIn + projOut
        const dAttnOut = matmulBackward(dXMid, bc.attnOut, b.wo, T, dModel, dModel, gb.wo);

        // Causal Multi-Head Attention backward
        const dQ = new Float64Array(T * dModel);
        const dK = new Float64Array(T * dModel);
        const dV = new Float64Array(T * dModel);

        for (let h = 0; h < nHeads; h++) {
          const hOff = h * dHead;
          for (let i = 0; i < T; i++) {
            const probBase = (h * T + i) * T;
            const dProbs = new Float64Array(i + 1);

            for (let j = 0; j <= i; j++) {
              const p = bc.attnProbs[probBase + j];
              let dp = 0;
              for (let d = 0; d < dHead; d++) {
                const da = dAttnOut[i * dModel + hOff + d];
                dp += da * bc.v[j * dModel + hOff + d];
                dV[j * dModel + hOff + d] += p * da;
              }
              dProbs[j] = dp;
            }

            // Softmax backward: dScore_j = p_j * (dProb_j - sum_k(p_k * dProb_k))
            let dotPDp = 0;
            for (let j = 0; j <= i; j++) {
              dotPDp += bc.attnProbs[probBase + j] * dProbs[j];
            }
            for (let j = 0; j <= i; j++) {
              const p = bc.attnProbs[probBase + j];
              const dScore = p * (dProbs[j] - dotPDp) * invSqrtD;
              for (let d = 0; d < dHead; d++) {
                dQ[i * dModel + hOff + d] += dScore * bc.k[j * dModel + hOff + d];
                dK[j * dModel + hOff + d] += dScore * bc.q[i * dModel + hOff + d];
              }
            }
          }
        }

        const dLn1Q = matmulBackward(dQ, bc.ln1.out, b.wq, T, dModel, dModel, gb.wq);
        const dLn1K = matmulBackward(dK, bc.ln1.out, b.wk, T, dModel, dModel, gb.wk);
        const dLn1V = matmulBackward(dV, bc.ln1.out, b.wv, T, dModel, dModel, gb.wv);

        const dLn1Out = new Float64Array(T * dModel);
        for (let i = 0; i < dLn1Out.length; i++) {
          dLn1Out[i] = dLn1Q[i] + dLn1K[i] + dLn1V[i];
        }

        // Optional LoRA backward on Q and V
        if (b.lora && gb.lora && bc.qLoraH && bc.vLoraH) {
          const loraScale = b.lora.alpha / b.lora.rank;
          const dQScaled = new Float64Array(dQ.length);
          const dVScaled = new Float64Array(dV.length);
          for (let i = 0; i < dQ.length; i++) {
            dQScaled[i] = dQ[i] * loraScale;
            dVScaled[i] = dV[i] * loraScale;
          }
          const dQLoraH = matmulBackward(dQScaled, bc.qLoraH, b.lora.wqB, T, b.lora.rank, dModel, gb.lora.wqB);
          const dLn1LoraQ = matmulBackward(dQLoraH, bc.ln1.out, b.lora.wqA, T, dModel, b.lora.rank, gb.lora.wqA);
          const dVLoraH = matmulBackward(dVScaled, bc.vLoraH, b.lora.wvB, T, b.lora.rank, dModel, gb.lora.wvB);
          const dLn1LoraV = matmulBackward(dVLoraH, bc.ln1.out, b.lora.wvA, T, dModel, b.lora.rank, gb.lora.wvA);
          for (let i = 0; i < dLn1Out.length; i++) {
            dLn1Out[i] += dLn1LoraQ[i] + dLn1LoraV[i];
          }
        }

        const dXInFromLn1 = layerNormBackward(dLn1Out, bc.ln1, T, dModel, b.ln1Gamma, gb.ln1Gamma, gb.ln1Beta);
        const dXPrev = new Float64Array(T * dModel);
        for (let i = 0; i < dXPrev.length; i++) {
          dXPrev[i] = dXMid[i] + dXInFromLn1[i];
        }
        dX = dXPrev;
      }

      // Backward into Token & Position Embeddings
      for (let t = 0; t < T; t++) {
        const tok = Math.max(0, Math.min(vocabSize - 1, sample.tokens[t]));
        const tokOff = tok * dModel;
        const posOff = t * dModel;
        const dxOff = t * dModel;
        for (let c = 0; c < dModel; c++) {
          gWte[tokOff + c] += dX[dxOff + c];
          gWpe[posOff + c] += dX[dxOff + c];
        }
      }
    }

    // Apply AdamW step across trainable tensors
    this.stepCount += 1;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);

    const pairs: Array<{ p: Float64Array; g: Float64Array; active: boolean; decay: boolean }> = [
      { p: this.model.wte, g: gWte, active: !this.loraOnly, decay: true },
      { p: this.model.wpe, g: gWpe, active: !this.loraOnly, decay: true },
      { p: this.model.lnFGamma, g: gLnFGamma, active: !this.loraOnly, decay: false },
      { p: this.model.lnFBeta, g: gLnFBeta, active: !this.loraOnly, decay: false },
      { p: this.model.lmHead, g: gLmHead, active: true, decay: true },
      { p: this.model.lmBias, g: gLmBias, active: true, decay: false },
    ];

    this.model.blocks.forEach((b, idx) => {
      const gb = gBlocks[idx];
      pairs.push(
        { p: b.ln1Gamma, g: gb.ln1Gamma, active: !this.loraOnly, decay: false },
        { p: b.ln1Beta, g: gb.ln1Beta, active: !this.loraOnly, decay: false },
        { p: b.wq, g: gb.wq, active: !this.loraOnly, decay: true },
        { p: b.wk, g: gb.wk, active: !this.loraOnly, decay: true },
        { p: b.wv, g: gb.wv, active: !this.loraOnly, decay: true },
        { p: b.wo, g: gb.wo, active: !this.loraOnly, decay: true },
        { p: b.ln2Gamma, g: gb.ln2Gamma, active: !this.loraOnly, decay: false },
        { p: b.ln2Beta, g: gb.ln2Beta, active: !this.loraOnly, decay: false },
        { p: b.fc1W, g: gb.fc1W, active: !this.loraOnly, decay: true },
        { p: b.fc1B, g: gb.fc1B, active: !this.loraOnly, decay: false },
        { p: b.fc2W, g: gb.fc2W, active: !this.loraOnly, decay: true },
        { p: b.fc2B, g: gb.fc2B, active: !this.loraOnly, decay: false }
      );
      if (b.lora && gb.lora) {
        pairs.push(
          { p: b.lora.wqA, g: gb.lora.wqA, active: true, decay: true },
          { p: b.lora.wqB, g: gb.lora.wqB, active: true, decay: true },
          { p: b.lora.wvA, g: gb.lora.wvA, active: true, decay: true },
          { p: b.lora.wvB, g: gb.lora.wvB, active: true, decay: true }
        );
      }
    });

    // Global gradient norm clipping (maxNorm = 1.0)
    let normSq = 0;
    for (const item of pairs) {
      if (!item.active) continue;
      for (let i = 0; i < item.g.length; i++) {
        normSq += item.g[i] * item.g[i];
      }
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > 1.0 ? 1.0 / norm : 1.0;

    for (const item of pairs) {
      if (!item.active) continue;
      let m = this.mMap.get(item.p);
      let v = this.vMap.get(item.p);
      if (!m || !v) {
        m = new Float64Array(item.p.length);
        v = new Float64Array(item.p.length);
        this.mMap.set(item.p, m);
        this.vMap.set(item.p, v);
      }
      for (let i = 0; i < item.p.length; i++) {
        const g = item.g[i] * clipScale;
        m[i] = beta1 * m[i] + (1 - beta1) * g;
        v[i] = beta2 * v[i] + (1 - beta2) * g * g;
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;
        if (item.decay) {
          item.p[i] -= this.lr * this.weightDecay * item.p[i];
        }
        item.p[i] -= (this.lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }

    return { loss: batchLoss / B };
  }
}

export function buildTokenSequences(
  tokenIds: number[],
  blockSize: number,
  stride = Math.max(1, Math.floor(blockSize / 2))
): Array<{ tokens: number[]; targets: number[] }> {
  const sequences: Array<{ tokens: number[]; targets: number[] }> = [];
  if (tokenIds.length < 2) {
    return sequences;
  }
  if (tokenIds.length <= blockSize) {
    sequences.push({
      tokens: tokenIds.slice(0, tokenIds.length - 1),
      targets: tokenIds.slice(1),
    });
    return sequences;
  }
  for (let i = 0; i + blockSize < tokenIds.length; i += stride) {
    sequences.push({
      tokens: tokenIds.slice(i, i + blockSize),
      targets: tokenIds.slice(i + 1, i + 1 + blockSize),
    });
  }
  // Ensure tail is covered
  const lastStart = Math.max(0, tokenIds.length - blockSize - 1);
  if (sequences.length === 0 || lastStart > 0) {
    sequences.push({
      tokens: tokenIds.slice(lastStart, lastStart + blockSize),
      targets: tokenIds.slice(lastStart + 1, lastStart + 1 + blockSize),
    });
  }
  return sequences;
}
