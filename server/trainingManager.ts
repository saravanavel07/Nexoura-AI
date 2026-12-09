import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import {
  CHECKPOINTS_DIR,
  DATASETS_DIR,
  ModelRecord,
  TrainingRunRecord,
  appendLog,
  readDb,
  updateDb,
} from './storage.ts';
import { NexoraTokenizer } from './tokenizer.ts';
import {
  AdamWTrainer,
  GPTConfig,
  GPTModel,
  SerializedCheckpoint,
  buildTokenSequences,
} from './gptEngine.ts';

const activeRunControllers = new Map<string, { stopRequested: boolean }>();

export function requestStopTraining(runId: string): boolean {
  const ctrl = activeRunControllers.get(runId);
  if (!ctrl) return false;
  ctrl.stopRequested = true;
  return true;
}

export function loadDatasetText(datasetId: string): { text: string; name: string } {
  const db = readDb();
  const ds = db.datasets.find((d) => d.id === datasetId);
  if (!ds) {
    throw new Error('Selected dataset was not found.');
  }
  const filePath = path.join(DATASETS_DIR, `${ds.id}_${ds.filename}`);
  if (!fs.existsSync(filePath)) {
    throw new Error(`Dataset file is missing on disk for "${ds.name}".`);
  }
  const text = fs.readFileSync(filePath, 'utf-8');
  return { text, name: ds.name };
}

export function loadCheckpoint(checkpointFile: string): SerializedCheckpoint {
  const fullPath = path.join(CHECKPOINTS_DIR, checkpointFile);
  if (!fs.existsSync(fullPath)) {
    throw new Error(`Checkpoint file "${checkpointFile}" not found.`);
  }
  return JSON.parse(fs.readFileSync(fullPath, 'utf-8')) as SerializedCheckpoint;
}

export function saveCheckpoint(checkpointFile: string, data: SerializedCheckpoint): number {
  if (!fs.existsSync(CHECKPOINTS_DIR)) {
    fs.mkdirSync(CHECKPOINTS_DIR, { recursive: true });
  }
  const fullPath = path.join(CHECKPOINTS_DIR, checkpointFile);
  const serialized = JSON.stringify(data);
  const tmp = `${fullPath}.tmp`;
  fs.writeFileSync(tmp, serialized, 'utf-8');
  fs.renameSync(tmp, fullPath);
  return Buffer.byteLength(serialized, 'utf-8');
}

function yieldTick(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

export interface StartScratchTrainingParams {
  modelName: string;
  architecture: 'gpt-decoder' | 'gpt-compact' | 'gpt-custom';
  datasetId: string;
  tokenizerMode: 'char' | 'word' | 'bpe';
  targetVocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  blockSize: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  trainSplit: number;
}

export function startScratchTraining(params: StartScratchTrainingParams): {
  modelId: string;
  runId: string;
} {
  const { text, name: datasetName } = loadDatasetText(params.datasetId);
  if (text.trim().length < 24) {
    throw new Error('Dataset must contain at least 24 characters of text to train a model.');
  }
  if (params.dModel % params.nHeads !== 0) {
    throw new Error(`Memory size (${params.dModel}) must divide evenly by attention heads (${params.nHeads}).`);
  }

  const tokenizer = NexoraTokenizer.train(text, params.tokenizerMode, params.targetVocabSize);
  const allIds = tokenizer.encode(text);
  if (allIds.length < 6) {
    throw new Error('Dataset produced too few tokens. Add more text or choose character tokenization.');
  }

  const splitIdx = Math.max(4, Math.floor(allIds.length * params.trainSplit));
  const trainIds = allIds.slice(0, splitIdx);
  const valIds = allIds.slice(splitIdx);

  const safeBlockSize = Math.max(4, Math.min(params.blockSize, Math.max(4, trainIds.length - 1)));
  const trainSeqs = buildTokenSequences(trainIds, safeBlockSize);
  const valSeqs = valIds.length >= 2 ? buildTokenSequences(valIds, safeBlockSize) : [];

  if (trainSeqs.length === 0) {
    throw new Error('Not enough training sequences could be built. Reduce context length or add more text.');
  }

  const gptConfig: GPTConfig = {
    vocabSize: tokenizer.vocabSize,
    dModel: params.dModel,
    nLayers: params.nLayers,
    nHeads: params.nHeads,
    blockSize: safeBlockSize,
  };

  const model = new GPTModel(gptConfig);
  const modelId = crypto.randomUUID();
  const runId = crypto.randomUUID();
  const checkpointFile = `${modelId}.json`;
  const initialSize = saveCheckpoint(checkpointFile, model.serialize(tokenizer.toJSON()));

  const stepsPerEpoch = Math.max(1, Math.min(20, Math.ceil(trainSeqs.length / Math.max(1, params.batchSize))));
  const totalSteps = params.epochs * stepsPerEpoch;
  const now = new Date().toISOString();

  const modelRecord: ModelRecord = {
    id: modelId,
    name: params.modelName.trim(),
    kind: 'base',
    datasetId: params.datasetId,
    datasetName,
    tokenizer: {
      mode: params.tokenizerMode,
      vocabSize: params.targetVocabSize,
      actualVocabSize: tokenizer.vocabSize,
      mergesCount: tokenizer.merges.length,
    },
    config: {
      architecture: params.architecture,
      ...gptConfig,
      parameterCount: model.countParameters(),
    },
    trainingConfig: {
      epochs: params.epochs,
      stepsPerEpoch,
      batchSize: params.batchSize,
      learningRate: params.learningRate,
      trainSplit: params.trainSplit,
    },
    status: 'training',
    finalLoss: null,
    finalValLoss: null,
    perplexity: null,
    checkpointFile,
    sizeBytes: initialSize,
    epochsCompleted: 0,
    createdAt: now,
    updatedAt: now,
  };

  const runRecord: TrainingRunRecord = {
    id: runId,
    modelId,
    modelName: modelRecord.name,
    runType: 'scratch',
    datasetId: params.datasetId,
    datasetName,
    status: 'running',
    totalSteps,
    currentStep: 0,
    totalEpochs: params.epochs,
    currentEpoch: 0,
    metrics: [],
    startedAt: now,
  };

  updateDb((db) => {
    db.models.unshift(modelRecord);
    db.trainingRuns.unshift(runRecord);
  });

  appendLog('info', 'Training', `Started training "${modelRecord.name}" (${modelRecord.config.parameterCount.toLocaleString()} parameters) on "${datasetName}".`);

  const ctrl = { stopRequested: false };
  activeRunControllers.set(runId, ctrl);

  // Execute real gradient-descent training loop asynchronously without blocking HTTP thread
  void (async () => {
    const trainer = new AdamWTrainer(model, params.learningRate, 0.01, false);
    let step = 0;
    let lastTrainLoss = 0;
    let lastValLoss: number | null = null;

    try {
      for (let epoch = 1; epoch <= params.epochs; epoch++) {
        for (let s = 0; s < stepsPerEpoch; s++) {
          if (ctrl.stopRequested) break;

          const startT = performance.now();
          const batch: Array<{ tokens: number[]; targets: number[] }> = [];
          for (let b = 0; b < params.batchSize; b++) {
            const idx = (s * params.batchSize + b) % trainSeqs.length;
            batch.push(trainSeqs[idx]);
          }

          const { loss } = trainer.trainBatch(batch);
          lastTrainLoss = loss;
          step += 1;

          // Compute validation loss at end of each epoch or every 5 steps
          if (valSeqs.length > 0 && (s === stepsPerEpoch - 1 || step % 5 === 0)) {
            let vLoss = 0;
            const evalCount = Math.min(4, valSeqs.length);
            for (let vi = 0; vi < evalCount; vi++) {
              vLoss += model.computeLoss(valSeqs[vi].tokens, valSeqs[vi].targets);
            }
            lastValLoss = vLoss / evalCount;
          }

          const elapsedSec = Math.max(0.001, (performance.now() - startT) / 1000);
          const processedTokens = batch.reduce((acc, item) => acc + item.tokens.length, 0);
          const tokensPerSec = Number((processedTokens / elapsedSec).toFixed(1));

          updateDb((db) => {
            const r = db.trainingRuns.find((item) => item.id === runId);
            if (r) {
              r.currentStep = step;
              r.currentEpoch = epoch;
              r.metrics.push({
                step,
                epoch,
                trainLoss: Number(lastTrainLoss.toFixed(4)),
                valLoss: lastValLoss !== null ? Number(lastValLoss.toFixed(4)) : null,
                tokensPerSec,
                timestamp: new Date().toISOString(),
              });
            }
            const m = db.models.find((item) => item.id === modelId);
            if (m) {
              m.epochsCompleted = epoch;
              m.finalLoss = Number(lastTrainLoss.toFixed(4));
              m.finalValLoss = lastValLoss !== null ? Number(lastValLoss.toFixed(4)) : null;
              m.updatedAt = new Date().toISOString();
            }
          });

          await yieldTick();
        }
        if (ctrl.stopRequested) break;
      }

      const finalSize = saveCheckpoint(checkpointFile, model.serialize(tokenizer.toJSON()));
      const finalStatus = ctrl.stopRequested ? 'stopped' : 'completed';
      const pplSource = lastValLoss ?? lastTrainLoss;
      const perplexity = Number(Math.min(99999, Math.exp(Math.min(11.5, pplSource))).toFixed(2));

      updateDb((db) => {
        const r = db.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = finalStatus;
          r.completedAt = new Date().toISOString();
        }
        const m = db.models.find((item) => item.id === modelId);
        if (m) {
          m.status = ctrl.stopRequested ? 'stopped' : 'ready';
          m.sizeBytes = finalSize;
          m.perplexity = perplexity;
          m.updatedAt = new Date().toISOString();
        }
      });

      appendLog(
        ctrl.stopRequested ? 'warning' : 'success',
        'Training',
        `Training ${finalStatus} for "${modelRecord.name}" — Final loss ${lastTrainLoss.toFixed(4)}, perplexity ${perplexity}.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unknown training error';
      updateDb((db) => {
        const r = db.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = 'failed';
          r.errorMessage = msg;
          r.completedAt = new Date().toISOString();
        }
        const m = db.models.find((item) => item.id === modelId);
        if (m) {
          m.status = 'failed';
          m.updatedAt = new Date().toISOString();
        }
      });
      appendLog('error', 'Training', `Training failed for "${modelRecord.name}": ${msg}`);
    } finally {
      activeRunControllers.delete(runId);
    }
  })();

  return { modelId, runId };
}

export interface StartFineTuneParams {
  baseModelId: string;
  newModelName: string;
  datasetId: string;
  method: 'full' | 'lora-adapter' | 'qlora-4bit';
  epochs: number;
  batchSize: number;
  learningRate: number;
  loraRank?: number;
}

export function startFineTuning(params: StartFineTuneParams): { modelId: string; runId: string } {
  const db = readDb();
  const baseModel = db.models.find((m) => m.id === params.baseModelId);
  if (!baseModel) {
    throw new Error('Base model not found.');
  }
  const { text, name: datasetName } = loadDatasetText(params.datasetId);
  const baseCkpt = loadCheckpoint(baseModel.checkpointFile);
  const { model, tokenizer } = GPTModel.deserialize(baseCkpt);

  const isLora = params.method === 'lora-adapter' || params.method === 'qlora-4bit';
  if (isLora) {
    model.attachLoraAdapters(params.loraRank ?? 4, (params.loraRank ?? 4) * 2);
  }

  const allIds = tokenizer.encode(text);
  if (allIds.length < 4) {
    throw new Error('Selected dataset has too few tokens for the base model tokenizer.');
  }

  const splitIdx = Math.max(4, Math.floor(allIds.length * 0.85));
  const trainIds = allIds.slice(0, splitIdx);
  const valIds = allIds.slice(splitIdx);
  const trainSeqs = buildTokenSequences(trainIds, model.config.blockSize);
  const valSeqs = valIds.length >= 2 ? buildTokenSequences(valIds, model.config.blockSize) : [];
  if (trainSeqs.length === 0) {
    throw new Error('Dataset is shorter than the model context window.');
  }

  const modelId = crypto.randomUUID();
  const runId = crypto.randomUUID();
  const checkpointFile = `${modelId}.json`;
  const quantBits = params.method === 'qlora-4bit' ? 4 : undefined;
  const initialSize = saveCheckpoint(checkpointFile, model.serialize(tokenizer.toJSON(), quantBits));

  const stepsPerEpoch = Math.max(1, Math.min(18, Math.ceil(trainSeqs.length / Math.max(1, params.batchSize))));
  const totalSteps = params.epochs * stepsPerEpoch;
  const now = new Date().toISOString();

  const newModelRecord: ModelRecord = {
    id: modelId,
    name: params.newModelName.trim(),
    kind: 'fine-tuned',
    parentModelId: baseModel.id,
    datasetId: params.datasetId,
    datasetName,
    tokenizer: baseModel.tokenizer,
    config: {
      ...baseModel.config,
      parameterCount: model.countParameters(),
    },
    trainingConfig: {
      epochs: params.epochs,
      stepsPerEpoch,
      batchSize: params.batchSize,
      learningRate: params.learningRate,
      trainSplit: 0.85,
    },
    status: 'training',
    finalLoss: null,
    finalValLoss: null,
    perplexity: null,
    checkpointFile,
    sizeBytes: initialSize,
    epochsCompleted: 0,
    createdAt: now,
    updatedAt: now,
  };

  const runRecord: TrainingRunRecord = {
    id: runId,
    modelId,
    modelName: newModelRecord.name,
    runType: 'fine-tune',
    method: params.method,
    datasetId: params.datasetId,
    datasetName,
    status: 'running',
    totalSteps,
    currentStep: 0,
    totalEpochs: params.epochs,
    currentEpoch: 0,
    metrics: [],
    startedAt: now,
  };

  updateDb((d) => {
    d.models.unshift(newModelRecord);
    d.trainingRuns.unshift(runRecord);
  });

  appendLog('info', 'Fine-Tuning', `Started ${params.method} fine-tuning of "${baseModel.name}" -> "${newModelRecord.name}" on "${datasetName}".`);

  const ctrl = { stopRequested: false };
  activeRunControllers.set(runId, ctrl);

  void (async () => {
    const trainer = new AdamWTrainer(model, params.learningRate, 0.01, isLora);
    let step = 0;
    let lastTrainLoss = 0;
    let lastValLoss: number | null = null;

    try {
      for (let epoch = 1; epoch <= params.epochs; epoch++) {
        for (let s = 0; s < stepsPerEpoch; s++) {
          if (ctrl.stopRequested) break;
          const startT = performance.now();
          const batch: Array<{ tokens: number[]; targets: number[] }> = [];
          for (let b = 0; b < params.batchSize; b++) {
            batch.push(trainSeqs[(s * params.batchSize + b) % trainSeqs.length]);
          }
          const { loss } = trainer.trainBatch(batch);
          lastTrainLoss = loss;
          step += 1;

          if (valSeqs.length > 0 && (s === stepsPerEpoch - 1 || step % 4 === 0)) {
            let vLoss = 0;
            const n = Math.min(4, valSeqs.length);
            for (let vi = 0; vi < n; vi++) {
              vLoss += model.computeLoss(valSeqs[vi].tokens, valSeqs[vi].targets);
            }
            lastValLoss = vLoss / n;
          }

          const elapsedSec = Math.max(0.001, (performance.now() - startT) / 1000);
          const processed = batch.reduce((acc, item) => acc + item.tokens.length, 0);
          const tokensPerSec = Number((processed / elapsedSec).toFixed(1));

          updateDb((d) => {
            const r = d.trainingRuns.find((item) => item.id === runId);
            if (r) {
              r.currentStep = step;
              r.currentEpoch = epoch;
              r.metrics.push({
                step,
                epoch,
                trainLoss: Number(lastTrainLoss.toFixed(4)),
                valLoss: lastValLoss !== null ? Number(lastValLoss.toFixed(4)) : null,
                tokensPerSec,
                timestamp: new Date().toISOString(),
              });
            }
            const m = d.models.find((item) => item.id === modelId);
            if (m) {
              m.epochsCompleted = epoch;
              m.finalLoss = Number(lastTrainLoss.toFixed(4));
              m.finalValLoss = lastValLoss !== null ? Number(lastValLoss.toFixed(4)) : null;
              m.updatedAt = new Date().toISOString();
            }
          });
          await yieldTick();
        }
        if (ctrl.stopRequested) break;
      }

      const finalSize = saveCheckpoint(checkpointFile, model.serialize(tokenizer.toJSON(), quantBits));
      const finalStatus = ctrl.stopRequested ? 'stopped' : 'completed';
      const pplSource = lastValLoss ?? lastTrainLoss;
      const perplexity = Number(Math.min(99999, Math.exp(Math.min(11.5, pplSource))).toFixed(2));

      updateDb((d) => {
        const r = d.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = finalStatus;
          r.completedAt = new Date().toISOString();
        }
        const m = d.models.find((item) => item.id === modelId);
        if (m) {
          m.status = ctrl.stopRequested ? 'stopped' : 'ready';
          m.sizeBytes = finalSize;
          m.perplexity = perplexity;
          m.updatedAt = new Date().toISOString();
        }
      });

      appendLog('success', 'Fine-Tuning', `Finished fine-tuning "${newModelRecord.name}" (loss ${lastTrainLoss.toFixed(4)}, perplexity ${perplexity}).`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Fine-tuning failed';
      updateDb((d) => {
        const r = d.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = 'failed';
          r.errorMessage = msg;
          r.completedAt = new Date().toISOString();
        }
        const m = d.models.find((item) => item.id === modelId);
        if (m) m.status = 'failed';
      });
      appendLog('error', 'Fine-Tuning', `Fine-tuning failed for "${newModelRecord.name}": ${msg}`);
    } finally {
      activeRunControllers.delete(runId);
    }
  })();

  return { modelId, runId };
}

export function startDistillation(params: {
  teacherModelId: string;
  studentName: string;
  epochs: number;
}): { modelId: string; runId: string } {
  const db = readDb();
  const teacherRecord = db.models.find((m) => m.id === params.teacherModelId);
  if (!teacherRecord) {
    throw new Error('Teacher model not found.');
  }
  const { text, name: datasetName } = loadDatasetText(teacherRecord.datasetId);
  const teacherCkpt = loadCheckpoint(teacherRecord.checkpointFile);
  const { model: teacherModel, tokenizer } = GPTModel.deserialize(teacherCkpt);

  const studentDModel = Math.max(16, Math.floor(teacherRecord.config.dModel / 2));
  const studentHeads = Math.max(1, Math.min(teacherRecord.config.nHeads, studentDModel >= 16 ? 2 : 1));
  const studentConfig: GPTConfig = {
    vocabSize: tokenizer.vocabSize,
    dModel: studentDModel - (studentDModel % studentHeads),
    nLayers: 1,
    nHeads: studentHeads,
    blockSize: teacherRecord.config.blockSize,
  };

  const studentModel = new GPTModel(studentConfig, 99);
  const allIds = tokenizer.encode(text);
  const trainSeqs = buildTokenSequences(allIds, studentConfig.blockSize);
  if (trainSeqs.length === 0) {
    throw new Error('Not enough tokens in source dataset for distillation.');
  }

  const modelId = crypto.randomUUID();
  const runId = crypto.randomUUID();
  const checkpointFile = `${modelId}.json`;
  const initialSize = saveCheckpoint(checkpointFile, studentModel.serialize(tokenizer.toJSON()));
  const stepsPerEpoch = Math.max(1, Math.min(12, Math.ceil(trainSeqs.length / 4)));
  const now = new Date().toISOString();

  const studentRecord: ModelRecord = {
    id: modelId,
    name: params.studentName.trim(),
    kind: 'distilled',
    parentModelId: teacherRecord.id,
    datasetId: teacherRecord.datasetId,
    datasetName,
    tokenizer: teacherRecord.tokenizer,
    config: {
      architecture: 'gpt-compact',
      ...studentConfig,
      parameterCount: studentModel.countParameters(),
    },
    trainingConfig: {
      epochs: params.epochs,
      stepsPerEpoch,
      batchSize: 4,
      learningRate: 0.008,
      trainSplit: 0.9,
    },
    status: 'training',
    finalLoss: null,
    finalValLoss: null,
    perplexity: null,
    checkpointFile,
    sizeBytes: initialSize,
    epochsCompleted: 0,
    createdAt: now,
    updatedAt: now,
  };

  const runRecord: TrainingRunRecord = {
    id: runId,
    modelId,
    modelName: studentRecord.name,
    runType: 'distill',
    datasetId: teacherRecord.datasetId,
    datasetName,
    status: 'running',
    totalSteps: params.epochs * stepsPerEpoch,
    currentStep: 0,
    totalEpochs: params.epochs,
    currentEpoch: 0,
    metrics: [],
    startedAt: now,
  };

  updateDb((d) => {
    d.models.unshift(studentRecord);
    d.trainingRuns.unshift(runRecord);
  });

  appendLog('info', 'Optimization', `Started knowledge distillation from "${teacherRecord.name}" to compact student "${studentRecord.name}".`);

  const ctrl = { stopRequested: false };
  activeRunControllers.set(runId, ctrl);

  void (async () => {
    const trainer = new AdamWTrainer(studentModel, 0.008, 0.01, false);
    let step = 0;
    let lastLoss = 0;

    try {
      for (let epoch = 1; epoch <= params.epochs; epoch++) {
        for (let s = 0; s < stepsPerEpoch; s++) {
          if (ctrl.stopRequested) break;
          const startT = performance.now();
          const batch: Array<{ tokens: number[]; targets: number[] }> = [];
          for (let b = 0; b < 4; b++) {
            batch.push(trainSeqs[(s * 4 + b) % trainSeqs.length]);
          }
          const { loss } = trainer.trainBatch(batch, teacherModel);
          lastLoss = loss;
          step += 1;

          const elapsedSec = Math.max(0.001, (performance.now() - startT) / 1000);
          const processed = batch.reduce((acc, item) => acc + item.tokens.length, 0);

          updateDb((d) => {
            const r = d.trainingRuns.find((item) => item.id === runId);
            if (r) {
              r.currentStep = step;
              r.currentEpoch = epoch;
              r.metrics.push({
                step,
                epoch,
                trainLoss: Number(lastLoss.toFixed(4)),
                valLoss: null,
                tokensPerSec: Number((processed / elapsedSec).toFixed(1)),
                timestamp: new Date().toISOString(),
              });
            }
            const m = d.models.find((item) => item.id === modelId);
            if (m) {
              m.epochsCompleted = epoch;
              m.finalLoss = Number(lastLoss.toFixed(4));
            }
          });
          await yieldTick();
        }
        if (ctrl.stopRequested) break;
      }

      const finalSize = saveCheckpoint(checkpointFile, studentModel.serialize(tokenizer.toJSON()));
      const perplexity = Number(Math.min(99999, Math.exp(Math.min(11.5, lastLoss))).toFixed(2));
      const origEvalSize = teacherRecord.sizeBytes;

      updateDb((d) => {
        const r = d.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = ctrl.stopRequested ? 'stopped' : 'completed';
          r.completedAt = new Date().toISOString();
        }
        const m = d.models.find((item) => item.id === modelId);
        if (m) {
          m.status = ctrl.stopRequested ? 'stopped' : 'ready';
          m.sizeBytes = finalSize;
          m.perplexity = perplexity;
          m.updatedAt = new Date().toISOString();
        }
        d.optimizations.unshift({
          id: crypto.randomUUID(),
          sourceModelId: teacherRecord.id,
          sourceModelName: teacherRecord.name,
          optimizedModelId: modelId,
          optimizedModelName: studentRecord.name,
          technique: 'distill',
          originalSizeBytes: origEvalSize,
          optimizedSizeBytes: finalSize,
          sizeReductionPct: origEvalSize > 0 ? Number((((origEvalSize - finalSize) / origEvalSize) * 100).toFixed(1)) : 0,
          sparsityPct: 0,
          reconstructionRmse: 0,
          originalPerplexity: teacherRecord.perplexity ?? perplexity,
          optimizedPerplexity: perplexity,
          speedupFactor: Number((teacherRecord.config.parameterCount / Math.max(1, studentModel.countParameters())).toFixed(2)),
          createdAt: new Date().toISOString(),
        });
      });

      appendLog('success', 'Optimization', `Completed distillation for "${studentRecord.name}" (${studentModel.countParameters().toLocaleString()} params).`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Distillation failed';
      updateDb((d) => {
        const r = d.trainingRuns.find((item) => item.id === runId);
        if (r) {
          r.status = 'failed';
          r.errorMessage = msg;
          r.completedAt = new Date().toISOString();
        }
        const m = d.models.find((item) => item.id === modelId);
        if (m) m.status = 'failed';
      });
      appendLog('error', 'Optimization', `Distillation failed: ${msg}`);
    } finally {
      activeRunControllers.delete(runId);
    }
  })();

  return { modelId, runId };
}
