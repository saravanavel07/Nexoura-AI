import test from 'node:test';
import assert from 'node:assert/strict';
import { NexoraTokenizer } from '../server/tokenizer.ts';
import { AdamWTrainer, GPTModel, buildTokenSequences } from '../server/gptEngine.ts';
import { embedText, cosineSimilarity, splitIntoChunks } from '../server/ragEngine.ts';
import { evaluateModelCheckpoint, pruneCheckpoint, quantizeCheckpoint } from '../server/evalAndOpt.ts';

test('Tokenizer supports char, word, and BPE round-trip', () => {
  const corpus = 'nexora builds local language models. nexora builds fast models.';
  for (const mode of ['char', 'word', 'bpe'] as const) {
    const tok = NexoraTokenizer.train(corpus, mode, 64);
    const ids = tok.encode('nexora builds models');
    assert.ok(ids.length > 0);
    const decoded = tok.decode(ids);
    assert.equal(decoded, 'nexora builds models');
  }
});

test('GPT model trains with decreasing cross-entropy loss and generates tokens', () => {
  const text = 'nexora studio builds local models. nexora studio runs fast. ';
  const tok = NexoraTokenizer.train(text, 'char', 64);
  const ids = tok.encode(text);
  const seqs = buildTokenSequences(ids, 12, 4);

  const model = new GPTModel({
    vocabSize: tok.vocabSize,
    dModel: 16,
    nLayers: 1,
    nHeads: 2,
    blockSize: 12,
  });

  const initialLoss = model.computeLoss(seqs[0].tokens, seqs[0].targets);
  const trainer = new AdamWTrainer(model, 0.02, 0.01, false);
  let latestLoss = initialLoss;
  for (let i = 0; i < 15; i++) {
    latestLoss = trainer.trainBatch(seqs.slice(0, 3)).loss;
  }

  assert.ok(latestLoss < initialLoss, `Expected loss ${latestLoss} < initial ${initialLoss}`);

  const gen = model.generate(tok, 'nexora', 10, 0.7, 5);
  assert.equal(gen.tokensGenerated, 10);
  assert.ok(gen.text.startsWith('nexora'));
});

test('LoRA adapter fine-tuning, evaluation, quantization, and pruning work end-to-end', () => {
  const text = 'clear documentation helps every team deploy local tools reliably.';
  const tok = NexoraTokenizer.train(text, 'char', 64);
  const model = new GPTModel({
    vocabSize: tok.vocabSize,
    dModel: 16,
    nLayers: 1,
    nHeads: 2,
    blockSize: 12,
  });

  model.attachLoraAdapters(2, 4);
  const ids = tok.encode(text);
  const seqs = buildTokenSequences(ids, 12, 4);
  const loraTrainer = new AdamWTrainer(model, 0.01, 0.01, true);
  const stepRes = loraTrainer.trainBatch(seqs.slice(0, 2));
  assert.ok(Number.isFinite(stepRes.loss));

  const ckpt = model.serialize(tok.toJSON());
  const evalRes = evaluateModelCheckpoint(ckpt, text);
  assert.ok(evalRes.perplexity > 0);
  assert.ok(evalRes.tokensPerSec > 0);

  const qRes = quantizeCheckpoint(ckpt, 8, text);
  assert.ok(qRes.reconstructionRmse >= 0);

  const pRes = pruneCheckpoint(ckpt, 30, text);
  assert.ok(pRes.actualSparsityPct >= 20);
});

test('RAG chunking and vector similarity retrieve matching text', () => {
  const doc =
    'Nexora stores uploaded PDF and TXT passages in a searchable vector index. Each answer cites the source passage.';
  const chunks = splitIntoChunks(doc, 70, 15);
  assert.ok(chunks.length >= 2);

  const qVec = embedText('Where are PDF passages stored?');
  const matchVec = embedText(chunks[0]);
  const unrelatedVec = embedText('Banana smoothie recipe with cinnamon');
  assert.ok(cosineSimilarity(qVec, matchVec) > cosineSimilarity(qVec, unrelatedVec));
});
