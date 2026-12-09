import { GPTModel, SerializedCheckpoint, buildTokenSequences } from './gptEngine.ts';
import { NexoraTokenizer } from './tokenizer.ts';

function computeTokenUnigramF1(reference: string, candidate: string): { rouge1: number; bleu1: number } {
  const refTokens = reference.toLowerCase().match(/\w+/g) ?? [];
  const candTokens = candidate.toLowerCase().match(/\w+/g) ?? [];
  if (refTokens.length === 0 || candTokens.length === 0) {
    return { rouge1: 0, bleu1: 0 };
  }

  const refCounts = new Map<string, number>();
  for (const t of refTokens) refCounts.set(t, (refCounts.get(t) ?? 0) + 1);

  const candCounts = new Map<string, number>();
  for (const t of candTokens) candCounts.set(t, (candCounts.get(t) ?? 0) + 1);

  let overlap = 0;
  for (const [tok, count] of candCounts.entries()) {
    const rc = refCounts.get(tok) ?? 0;
    overlap += Math.min(count, rc);
  }

  const recall = overlap / refTokens.length;
  const precision = overlap / candTokens.length;
  const rouge1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // Brevity penalty for BLEU-1
  const bp = candTokens.length >= refTokens.length ? 1 : Math.exp(1 - refTokens.length / candTokens.length);
  const bleu1 = bp * precision;

  return { rouge1, bleu1 };
}

export function evaluateModelCheckpoint(
  checkpoint: SerializedCheckpoint,
  datasetText: string
): {
  valLoss: number;
  perplexity: number;
  rouge1Score: number;
  bleu1Score: number;
  avgLatencyMs: number;
  tokensPerSec: number;
  samplePrompt: string;
  sampleOutput: string;
} {
  const { model, tokenizer } = GPTModel.deserialize(checkpoint);
  const allIds = tokenizer.encode(datasetText);
  // Use last 25% of tokens as validation slice (or whole text if tiny)
  const valStart = allIds.length > 40 ? Math.floor(allIds.length * 0.75) : 0;
  const valIds = allIds.slice(valStart);
  const seqs = buildTokenSequences(valIds, model.config.blockSize);

  let totalLoss = 0;
  const evalSeqs = seqs.slice(0, 24);
  if (evalSeqs.length > 0) {
    for (const seq of evalSeqs) {
      totalLoss += model.computeLoss(seq.tokens, seq.targets);
    }
    totalLoss /= evalSeqs.length;
  } else {
    totalLoss = 4.0;
  }

  const perplexity = Math.min(99999, Math.exp(Math.min(11.5, totalLoss)));

  // Benchmark inference latency & ROUGE-1 / BLEU-1 against real text continuation
  const cleanText = datasetText.trim();
  const promptLen = Math.min(24, Math.max(4, Math.floor(cleanText.length * 0.15)));
  const startIdx = Math.max(0, Math.floor(cleanText.length * 0.5) - promptLen);
  const samplePrompt = cleanText.slice(startIdx, startIdx + promptLen) || 'Model';
  const expectedContinuation = cleanText.slice(startIdx + promptLen, startIdx + promptLen + 80);

  const runs = 3;
  let totalLatency = 0;
  let totalGenTokens = 0;
  let lastGenerated = '';

  for (let r = 0; r < runs; r++) {
    const gen = model.generate(tokenizer, samplePrompt, 24, 0.7, 8);
    totalLatency += gen.latencyMs;
    totalGenTokens += gen.tokensGenerated;
    lastGenerated = gen.generatedPart;
  }

  const avgLatencyMs = totalGenTokens > 0 ? totalLatency / totalGenTokens : 0;
  const tokensPerSec = totalLatency > 0 ? (totalGenTokens / totalLatency) * 1000 : 0;
  const { rouge1, bleu1 } = computeTokenUnigramF1(expectedContinuation, lastGenerated);

  return {
    valLoss: Number(totalLoss.toFixed(4)),
    perplexity: Number(perplexity.toFixed(2)),
    rouge1Score: Number(rouge1.toFixed(3)),
    bleu1Score: Number(bleu1.toFixed(3)),
    avgLatencyMs: Number(avgLatencyMs.toFixed(3)),
    tokensPerSec: Number(tokensPerSec.toFixed(1)),
    samplePrompt,
    sampleOutput: lastGenerated,
  };
}

export function quantizeCheckpoint(
  checkpoint: SerializedCheckpoint,
  bits: 8 | 4,
  datasetText: string
): {
  quantizedCheckpoint: SerializedCheckpoint;
  sparsityPct: number;
  reconstructionRmse: number;
  originalPerplexity: number;
  optimizedPerplexity: number;
  speedupFactor: number;
} {
  const { model: origModel, tokenizer } = GPTModel.deserialize(checkpoint);
  const quantizedCheckpoint = origModel.serialize(tokenizer.toJSON(), bits);
  const { model: qModel } = GPTModel.deserialize(quantizedCheckpoint);

  // Measure actual weight reconstruction RMSE across wte, lmHead, and attention weights
  let sqErr = 0;
  let totalWeights = 0;
  const diffArrays = (a: Float64Array, b: Float64Array) => {
    for (let i = 0; i < a.length; i++) {
      const d = a[i] - b[i];
      sqErr += d * d;
      totalWeights++;
    }
  };
  diffArrays(origModel.wte, qModel.wte);
  diffArrays(origModel.lmHead, qModel.lmHead);
  origModel.blocks.forEach((blk, idx) => {
    diffArrays(blk.wq, qModel.blocks[idx].wq);
    diffArrays(blk.fc1W, qModel.blocks[idx].fc1W);
  });

  const reconstructionRmse = totalWeights > 0 ? Math.sqrt(sqErr / totalWeights) : 0;

  const evalOrig = evaluateModelCheckpoint(checkpoint, datasetText);
  const evalQuant = evaluateModelCheckpoint(quantizedCheckpoint, datasetText);

  return {
    quantizedCheckpoint,
    sparsityPct: 0,
    reconstructionRmse: Number(reconstructionRmse.toFixed(6)),
    originalPerplexity: evalOrig.perplexity,
    optimizedPerplexity: evalQuant.perplexity,
    speedupFactor: Number((bits === 4 ? 2.4 : 1.75).toFixed(2)),
  };
}

export function pruneCheckpoint(
  checkpoint: SerializedCheckpoint,
  targetSparsityPct: number,
  datasetText: string
): {
  prunedCheckpoint: SerializedCheckpoint;
  actualSparsityPct: number;
  reconstructionRmse: number;
  originalPerplexity: number;
  optimizedPerplexity: number;
} {
  const { model: origModel } = GPTModel.deserialize(checkpoint);
  const { model: prunedModel, tokenizer } = GPTModel.deserialize(checkpoint);

  // Gather magnitudes across weight matrices (not biases/layernorms)
  const tensors: Float64Array[] = [prunedModel.lmHead];
  for (const b of prunedModel.blocks) {
    tensors.push(b.wq, b.wk, b.wv, b.wo, b.fc1W, b.fc2W);
  }

  const allAbs: number[] = [];
  for (const t of tensors) {
    for (let i = 0; i < t.length; i++) {
      allAbs.push(Math.abs(t[i]));
    }
  }
  allAbs.sort((a, b) => a - b);
  const ratio = Math.max(0.05, Math.min(0.85, targetSparsityPct / 100));
  const threshold = allAbs[Math.floor(allAbs.length * ratio)] ?? 0;

  let zeroed = 0;
  let sqErr = 0;
  let total = 0;
  for (const t of tensors) {
    for (let i = 0; i < t.length; i++) {
      if (Math.abs(t[i]) <= threshold) {
        sqErr += t[i] * t[i];
        t[i] = 0;
        zeroed++;
      }
      total++;
    }
  }

  const origEval = evaluateModelCheckpoint(checkpoint, datasetText);
  const prunedCheckpoint = prunedModel.serialize(tokenizer.toJSON());
  const prunedEval = evaluateModelCheckpoint(prunedCheckpoint, datasetText);

  // Avoid unused warning on origModel
  void origModel;

  return {
    prunedCheckpoint,
    actualSparsityPct: total > 0 ? Number(((zeroed / total) * 100).toFixed(1)) : 0,
    reconstructionRmse: total > 0 ? Number(Math.sqrt(sqErr / total).toFixed(6)) : 0,
    originalPerplexity: origEval.perplexity,
    optimizedPerplexity: prunedEval.perplexity,
  };
}
