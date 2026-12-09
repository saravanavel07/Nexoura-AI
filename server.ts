import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import os from 'os';
import path from 'path';
import crypto from 'crypto';
import {
  CHECKPOINTS_DIR,
  DATASETS_DIR,
  DatasetRecord,
  ModelRecord,
  appendLog,
  deleteCredential,
  readCredentials,
  readDb,
  saveCredential,
  updateDb,
  validateCredentialFormat,
} from './server/storage.ts';
import { NexoraTokenizer } from './server/tokenizer.ts';
import { GPTModel } from './server/gptEngine.ts';
import {
  addDocumentToIndex,
  deleteVectorIndex,
  evaluateRetrieval,
  extractDocumentText,
  searchCollection,
  synthesizeGroundedAnswer,
} from './server/ragEngine.ts';
import {
  evaluateModelCheckpoint,
  pruneCheckpoint,
  quantizeCheckpoint,
} from './server/evalAndOpt.ts';
import {
  loadCheckpoint,
  loadDatasetText,
  requestStopTraining,
  saveCheckpoint,
  startDistillation,
  startFineTuning,
  startScratchTraining,
} from './server/trainingManager.ts';

const STARTER_DATASETS: Record<string, { name: string; filename: string; content: string }> = {
  handbook: {
    name: 'Product Engineering Handbook',
    filename: 'engineering_handbook.txt',
    content: [
      'Nexora Studio builds modular language tools with clear checkpoints and verifiable results.',
      'Every model begins with clean text data, a consistent tokenizer, and measured training rounds.',
      'Smaller models train quickly on standard CPUs and can be tuned later on focused domain notes.',
      'Document retrieval splits manuals into overlapping passages so answers point back to exact sources.',
      'Evaluating validation loss and response speed ensures models remain reliable before deployment.',
      'Quantizing saved weights reduces memory footprint while keeping generated responses coherent.',
      'Local API endpoints accept prompt text and return structured JSON with timing telemetry.',
      'Clear logs help teams track each dataset upload, training run, and deployment change over time.',
    ].join('\n'),
  },
  support: {
    name: 'Customer Support Replies',
    filename: 'support_replies.csv',
    content: [
      'category,prompt,reply',
      'billing,"How do I update my billing card?","Open Settings, choose Billing, and save your updated payment card details."',
      'security,"Where are credentials stored?","Credentials are kept encrypted on the local server and masked in every screen."',
      'export,"Can I download my trained model?","Yes, open Model Deployment or Optimization to export your checkpoint bundle."',
      'rag,"What files work in Document Q&A?","Upload PDF, TXT, or CSV documents to index searchable passages with citations."',
      'training,"How long does a small run take?","Compact models complete 10 training rounds in a few seconds on standard hardware."',
    ].join('\n'),
  },
};

export function createApp() {
  const app = express();
  app.use(express.json({ limit: '30mb' }));

  // Health & real host hardware status
  app.get('/api/system/status', (_req, res) => {
    const cpus = os.cpus();
    const totalMemBytes = os.totalmem();
    const freeMemBytes = os.freemem();
    const usedMemBytes = totalMemBytes - freeMemBytes;
    const loadAvg = os.loadavg();
    const procMem = process.memoryUsage();
    const db = readDb();

    res.json({
      status: 'operational',
      platform: `${os.platform()} ${os.arch()}`,
      nodeVersion: process.version,
      cpuModel: cpus[0]?.model ?? 'Standard CPU',
      cpuCores: cpus.length,
      cpuLoad1m: Number((loadAvg[0] ?? 0).toFixed(2)),
      memoryTotalMb: Math.round(totalMemBytes / (1024 * 1024)),
      memoryUsedMb: Math.round(usedMemBytes / (1024 * 1024)),
      memoryUsagePct: Number(((usedMemBytes / Math.max(1, totalMemBytes)) * 100).toFixed(1)),
      processRssMb: Math.round(procMem.rss / (1024 * 1024)),
      accelerator: 'CPU Execution Engine (GPU optional when CUDA/PyTorch host attached)',
      uptimeSec: Math.round(process.uptime()),
      counts: {
        models: db.models.length,
        trainingNow: db.trainingRuns.filter((r) => r.status === 'running').length,
        completedExperiments: db.trainingRuns.filter((r) => r.status === 'completed').length,
        datasets: db.datasets.length,
        totalEpochs: db.models.reduce((sum, m) => sum + m.epochsCompleted, 0),
        ragCollections: db.ragCollections.length,
        deployments: db.deployments.filter((d) => d.status === 'active').length,
      },
    });
  });

  // Full state snapshot for dashboard & studios
  app.get('/api/state', (_req, res) => {
    const db = readDb();
    res.json({
      ...db,
      credentials: readCredentials(),
    });
  });

  // --- Datasets ---
  app.post('/api/datasets', (req, res) => {
    try {
      const { name, filename, content, format } = req.body as {
        name?: string;
        filename?: string;
        content?: string;
        format?: 'txt' | 'csv' | 'json';
      };

      if (!content || content.trim().length < 10) {
        res.status(400).json({ error: 'Dataset content must contain at least 10 characters.' });
        return;
      }

      const cleanName = (name ?? filename ?? 'Untitled Dataset').trim();
      const safeFile = (filename ?? `${cleanName.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.txt`).replace(/[^a-zA-Z0-9._-]/g, '_');
      const detectedFormat: 'txt' | 'csv' | 'json' =
        format ?? (safeFile.endsWith('.csv') ? 'csv' : safeFile.endsWith('.json') ? 'json' : 'txt');

      const id = crypto.randomUUID();
      if (!fs.existsSync(DATASETS_DIR)) fs.mkdirSync(DATASETS_DIR, { recursive: true });
      const diskPath = path.join(DATASETS_DIR, `${id}_${safeFile}`);
      fs.writeFileSync(diskPath, content, 'utf-8');

      const words = content.trim().split(/\s+/).filter(Boolean);
      const lines = content.split(/\r?\n/);

      const record: DatasetRecord = {
        id,
        name: cleanName,
        filename: safeFile,
        format: detectedFormat,
        sizeBytes: Buffer.byteLength(content, 'utf-8'),
        charCount: content.length,
        wordCount: words.length,
        lineCount: lines.length,
        preview: content.slice(0, 400),
        createdAt: new Date().toISOString(),
      };

      updateDb((db) => {
        db.datasets.unshift(record);
      });
      appendLog('success', 'Datasets', `Saved dataset "${record.name}" (${record.wordCount.toLocaleString()} words).`);
      res.status(201).json(record);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to save dataset.' });
    }
  });

  app.post('/api/datasets/starter', (req, res) => {
    try {
      const { key } = req.body as { key?: string };
      const sample = STARTER_DATASETS[key ?? 'handbook'] ?? STARTER_DATASETS.handbook;
      const id = crypto.randomUUID();
      if (!fs.existsSync(DATASETS_DIR)) fs.mkdirSync(DATASETS_DIR, { recursive: true });
      const diskPath = path.join(DATASETS_DIR, `${id}_${sample.filename}`);
      fs.writeFileSync(diskPath, sample.content, 'utf-8');

      const record: DatasetRecord = {
        id,
        name: sample.name,
        filename: sample.filename,
        format: sample.filename.endsWith('.csv') ? 'csv' : 'txt',
        sizeBytes: Buffer.byteLength(sample.content, 'utf-8'),
        charCount: sample.content.length,
        wordCount: sample.content.trim().split(/\s+/).length,
        lineCount: sample.content.split('\n').length,
        preview: sample.content.slice(0, 400),
        createdAt: new Date().toISOString(),
      };

      updateDb((db) => {
        db.datasets.unshift(record);
      });
      appendLog('info', 'Datasets', `Loaded starter dataset "${record.name}".`);
      res.status(201).json(record);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load starter dataset.' });
    }
  });

  app.get('/api/datasets/:id/content', (req, res) => {
    try {
      const { text, name } = loadDatasetText(req.params.id);
      res.json({ id: req.params.id, name, content: text });
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Dataset not found.' });
    }
  });

  app.delete('/api/datasets/:id', (req, res) => {
    const db = readDb();
    const target = db.datasets.find((d) => d.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'Dataset not found.' });
      return;
    }
    const diskPath = path.join(DATASETS_DIR, `${target.id}_${target.filename}`);
    if (fs.existsSync(diskPath)) fs.unlinkSync(diskPath);
    updateDb((d) => {
      d.datasets = d.datasets.filter((item) => item.id !== req.params.id);
    });
    appendLog('info', 'Datasets', `Deleted dataset "${target.name}".`);
    res.json({ ok: true });
  });

  // --- Tokenizer Laboratory ---
  app.post('/api/tokenizer/analyze', (req, res) => {
    try {
      const { datasetId, customCorpus, mode, vocabSize, sampleText } = req.body as {
        datasetId?: string;
        customCorpus?: string;
        mode: 'char' | 'word' | 'bpe';
        vocabSize?: number;
        sampleText?: string;
      };

      let corpus = customCorpus ?? '';
      if (datasetId) {
        corpus = loadDatasetText(datasetId).text;
      }
      if (!corpus.trim()) {
        res.status(400).json({ error: 'Provide a dataset or training text to build the tokenizer.' });
        return;
      }

      const tokenizer = NexoraTokenizer.train(corpus, mode ?? 'bpe', vocabSize ?? 128);
      const testStr = (sampleText && sampleText.length > 0 ? sampleText : corpus.slice(0, 140));
      const pieces = tokenizer.tokenizePieces(testStr);
      const decoded = tokenizer.decode(pieces.map((p) => p.id));

      res.json({
        mode: tokenizer.mode,
        vocabSize: tokenizer.vocabSize,
        mergesCount: tokenizer.merges.length,
        mergesSample: tokenizer.merges.slice(0, 24).map(([a, b]) => `${a} + ${b} -> ${a + b}`),
        vocabSample: tokenizer.vocab.slice(0, 48),
        sampleText: testStr,
        pieces,
        decoded,
        compressionRatio: pieces.length > 0 ? Number((testStr.length / pieces.length).toFixed(2)) : 1,
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Tokenizer analysis failed.' });
    }
  });

  // --- Training & Model Creation ---
  app.post('/api/training/scratch', (req, res) => {
    try {
      const body = req.body as {
        modelName?: string;
        architecture?: 'gpt-decoder' | 'gpt-compact' | 'gpt-custom';
        datasetId?: string;
        tokenizerMode?: 'char' | 'word' | 'bpe';
        targetVocabSize?: number;
        dModel?: number;
        nLayers?: number;
        nHeads?: number;
        blockSize?: number;
        epochs?: number;
        batchSize?: number;
        learningRate?: number;
        trainSplit?: number;
      };

      if (!body.modelName || !body.modelName.trim()) {
        res.status(400).json({ error: 'Please enter a model name.' });
        return;
      }
      if (!body.datasetId) {
        res.status(400).json({ error: 'Please select a dataset.' });
        return;
      }

      const result = startScratchTraining({
        modelName: body.modelName,
        architecture: body.architecture ?? 'gpt-decoder',
        datasetId: body.datasetId,
        tokenizerMode: body.tokenizerMode ?? 'char',
        targetVocabSize: Math.max(24, Math.min(512, Number(body.targetVocabSize ?? 128))),
        dModel: Math.max(16, Math.min(64, Number(body.dModel ?? 24))),
        nLayers: Math.max(1, Math.min(4, Number(body.nLayers ?? 2))),
        nHeads: Math.max(1, Math.min(4, Number(body.nHeads ?? 2))),
        blockSize: Math.max(6, Math.min(32, Number(body.blockSize ?? 16))),
        epochs: Math.max(1, Math.min(40, Number(body.epochs ?? 8))),
        batchSize: Math.max(1, Math.min(16, Number(body.batchSize ?? 4))),
        learningRate: Math.max(0.0001, Math.min(0.05, Number(body.learningRate ?? 0.008))),
        trainSplit: Math.max(0.5, Math.min(0.95, Number(body.trainSplit ?? 0.85))),
      });
      res.status(202).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Could not start training.' });
    }
  });

  app.post('/api/training/fine-tune', (req, res) => {
    try {
      const body = req.body as {
        baseModelId?: string;
        newModelName?: string;
        datasetId?: string;
        method?: 'full' | 'lora-adapter' | 'qlora-4bit';
        epochs?: number;
        batchSize?: number;
        learningRate?: number;
        loraRank?: number;
      };
      if (!body.baseModelId || !body.datasetId || !body.newModelName?.trim()) {
        res.status(400).json({ error: 'Base model, fine-tuning dataset, and new model name are required.' });
        return;
      }
      const result = startFineTuning({
        baseModelId: body.baseModelId,
        newModelName: body.newModelName,
        datasetId: body.datasetId,
        method: body.method ?? 'lora-adapter',
        epochs: Math.max(1, Math.min(30, Number(body.epochs ?? 6))),
        batchSize: Math.max(1, Math.min(12, Number(body.batchSize ?? 4))),
        learningRate: Math.max(0.0001, Math.min(0.05, Number(body.learningRate ?? 0.006))),
        loraRank: Math.max(2, Math.min(16, Number(body.loraRank ?? 4))),
      });
      res.status(202).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Could not start fine-tuning.' });
    }
  });

  app.post('/api/training/:runId/stop', (req, res) => {
    const stopped = requestStopTraining(req.params.runId);
    if (!stopped) {
      res.status(404).json({ error: 'Active training run not found.' });
      return;
    }
    res.json({ ok: true });
  });

  // --- Model Generation & Management ---
  app.post('/api/models/:id/generate', (req, res) => {
    try {
      const db = readDb();
      const modelRec = db.models.find((m) => m.id === req.params.id);
      if (!modelRec) {
        res.status(404).json({ error: 'Model not found.' });
        return;
      }
      const { prompt, maxTokens, temperature, topK } = req.body as {
        prompt?: string;
        maxTokens?: number;
        temperature?: number;
        topK?: number;
      };

      const ckpt = loadCheckpoint(modelRec.checkpointFile);
      const { model, tokenizer } = GPTModel.deserialize(ckpt);
      const result = model.generate(
        tokenizer,
        prompt ?? 'Nexora',
        Math.max(4, Math.min(160, Number(maxTokens ?? 48))),
        Math.max(0.1, Math.min(2.0, Number(temperature ?? 0.8))),
        Math.max(1, Math.min(40, Number(topK ?? 10)))
      );

      res.json({
        modelId: modelRec.id,
        modelName: modelRec.name,
        ...result,
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Generation failed.' });
    }
  });

  app.get('/api/models/:id/export', (req, res) => {
    try {
      const db = readDb();
      const modelRec = db.models.find((m) => m.id === req.params.id);
      if (!modelRec) {
        res.status(404).json({ error: 'Model not found.' });
        return;
      }
      const ckpt = loadCheckpoint(modelRec.checkpointFile);
      res.setHeader('Content-Disposition', `attachment; filename="${modelRec.name.replace(/[^a-z0-9_-]/gi, '_')}_checkpoint.json"`);
      res.json(ckpt);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Export failed.' });
    }
  });

  app.delete('/api/models/:id', (req, res) => {
    const db = readDb();
    const target = db.models.find((m) => m.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'Model not found.' });
      return;
    }
    const ckptPath = path.join(CHECKPOINTS_DIR, target.checkpointFile);
    if (fs.existsSync(ckptPath)) fs.unlinkSync(ckptPath);
    updateDb((d) => {
      d.models = d.models.filter((m) => m.id !== req.params.id);
      d.deployments = d.deployments.filter((dep) => dep.modelId !== req.params.id);
    });
    appendLog('info', 'Models', `Deleted model "${target.name}".`);
    res.json({ ok: true });
  });

  // --- Evaluation ---
  app.post('/api/evaluate', (req, res) => {
    try {
      const { modelId, datasetId } = req.body as { modelId?: string; datasetId?: string };
      const db = readDb();
      const modelRec = db.models.find((m) => m.id === modelId);
      if (!modelRec) {
        res.status(404).json({ error: 'Model not found.' });
        return;
      }
      const targetDatasetId = datasetId ?? modelRec.datasetId;
      const { text, name: datasetName } = loadDatasetText(targetDatasetId);
      const ckpt = loadCheckpoint(modelRec.checkpointFile);
      const metrics = evaluateModelCheckpoint(ckpt, text);

      const record = {
        id: crypto.randomUUID(),
        modelId: modelRec.id,
        modelName: modelRec.name,
        datasetId: targetDatasetId,
        datasetName,
        ...metrics,
        createdAt: new Date().toISOString(),
      };

      updateDb((d) => {
        d.evaluations.unshift(record);
        const m = d.models.find((item) => item.id === modelRec.id);
        if (m) {
          m.finalValLoss = metrics.valLoss;
          m.perplexity = metrics.perplexity;
          m.updatedAt = new Date().toISOString();
        }
      });

      appendLog('success', 'Evaluation', `Evaluated "${modelRec.name}" on "${datasetName}" — Perplexity ${metrics.perplexity}, ${metrics.tokensPerSec} tok/s.`);
      res.status(201).json(record);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Evaluation failed.' });
    }
  });

  // --- Optimization (Quantization, Pruning, Distillation) ---
  app.post('/api/optimize', (req, res) => {
    try {
      const { modelId, technique, sparsityPct, newName, epochs } = req.body as {
        modelId?: string;
        technique?: 'quantize-8bit' | 'quantize-4bit' | 'prune-magnitude' | 'distill';
        sparsityPct?: number;
        newName?: string;
        epochs?: number;
      };

      const db = readDb();
      const source = db.models.find((m) => m.id === modelId);
      if (!source) {
        res.status(404).json({ error: 'Source model not found.' });
        return;
      }

      if (technique === 'distill') {
        const result = startDistillation({
          teacherModelId: source.id,
          studentName: newName?.trim() || `${source.name} Compact`,
          epochs: Math.max(1, Math.min(20, Number(epochs ?? 6))),
        });
        res.status(202).json({ async: true, ...result });
        return;
      }

      const { text } = loadDatasetText(source.datasetId);
      const sourceCkpt = loadCheckpoint(source.checkpointFile);
      const optId = crypto.randomUUID();
      const optCkptFile = `${optId}.json`;

      let newCheckpoint;
      let sparsity = 0;
      let rmse = 0;
      let origPpl = 0;
      let optPpl = 0;
      let speedup = 1.0;
      let kind: ModelRecord['kind'] = 'quantized';
      const chosenTech = technique ?? 'quantize-8bit';

      if (chosenTech === 'prune-magnitude') {
        const resPrune = pruneCheckpoint(sourceCkpt, Number(sparsityPct ?? 35), text);
        newCheckpoint = resPrune.prunedCheckpoint;
        sparsity = resPrune.actualSparsityPct;
        rmse = resPrune.reconstructionRmse;
        origPpl = resPrune.originalPerplexity;
        optPpl = resPrune.optimizedPerplexity;
        speedup = Number((1 + sparsity / 100).toFixed(2));
        kind = 'pruned';
      } else {
        const bits = chosenTech === 'quantize-4bit' ? 4 : 8;
        const resQuant = quantizeCheckpoint(sourceCkpt, bits, text);
        newCheckpoint = resQuant.quantizedCheckpoint;
        sparsity = resQuant.sparsityPct;
        rmse = resQuant.reconstructionRmse;
        origPpl = resQuant.originalPerplexity;
        optPpl = resQuant.optimizedPerplexity;
        speedup = resQuant.speedupFactor;
        kind = 'quantized';
      }

      const optSize = saveCheckpoint(optCkptFile, newCheckpoint);
      const now = new Date().toISOString();
      const optModelName =
        newName?.trim() ||
        `${source.name} (${chosenTech === 'prune-magnitude' ? `${sparsity}% Pruned` : chosenTech === 'quantize-4bit' ? '4-bit' : '8-bit'})`;

      const newModel: ModelRecord = {
        ...source,
        id: optId,
        name: optModelName,
        kind,
        parentModelId: source.id,
        checkpointFile: optCkptFile,
        sizeBytes: optSize,
        perplexity: optPpl,
        status: 'ready',
        createdAt: now,
        updatedAt: now,
      };

      const sizeReductionPct =
        source.sizeBytes > 0 ? Number((((source.sizeBytes - optSize) / source.sizeBytes) * 100).toFixed(1)) : 0;

      const optRecord = {
        id: crypto.randomUUID(),
        sourceModelId: source.id,
        sourceModelName: source.name,
        optimizedModelId: optId,
        optimizedModelName: optModelName,
        technique: chosenTech,
        originalSizeBytes: source.sizeBytes,
        optimizedSizeBytes: optSize,
        sizeReductionPct,
        sparsityPct: sparsity,
        reconstructionRmse: rmse,
        originalPerplexity: origPpl,
        optimizedPerplexity: optPpl,
        speedupFactor: speedup,
        createdAt: now,
      };

      updateDb((d) => {
        d.models.unshift(newModel);
        d.optimizations.unshift(optRecord);
      });

      appendLog('success', 'Optimization', `Applied ${chosenTech} to "${source.name}" -> "${optModelName}" (${sizeReductionPct}% size change).`);
      res.status(201).json(optRecord);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Optimization failed.' });
    }
  });

  // --- RAG Document Q&A ---
  app.post('/api/rag/collections', (req, res) => {
    try {
      const { name, chunkSize, chunkOverlap } = req.body as {
        name?: string;
        chunkSize?: number;
        chunkOverlap?: number;
      };
      if (!name?.trim()) {
        res.status(400).json({ error: 'Collection name is required.' });
        return;
      }
      const now = new Date().toISOString();
      const collection = {
        id: crypto.randomUUID(),
        name: name.trim(),
        chunkSize: Math.max(100, Math.min(1800, Number(chunkSize ?? 420))),
        chunkOverlap: Math.max(0, Math.min(400, Number(chunkOverlap ?? 80))),
        documentCount: 0,
        chunkCount: 0,
        documents: [],
        createdAt: now,
        updatedAt: now,
      };
      updateDb((d) => {
        d.ragCollections.unshift(collection);
      });
      appendLog('info', 'Document Q&A', `Created document collection "${collection.name}".`);
      res.status(201).json(collection);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Could not create collection.' });
    }
  });

  app.post('/api/rag/collections/:id/documents', async (req, res) => {
    try {
      const db = readDb();
      const col = db.ragCollections.find((c) => c.id === req.params.id);
      if (!col) {
        res.status(404).json({ error: 'Document collection not found.' });
        return;
      }
      const { filename, base64Content, plainText } = req.body as {
        filename?: string;
        base64Content?: string;
        plainText?: string;
      };
      const cleanFilename = (filename ?? 'document.txt').trim();
      const buffer = base64Content
        ? Buffer.from(base64Content, 'base64')
        : Buffer.from(plainText ?? '', 'utf-8');

      if (buffer.length === 0) {
        res.status(400).json({ error: 'Uploaded document is empty.' });
        return;
      }

      const { text, format } = await extractDocumentText(cleanFilename, buffer);
      const { documentId, chunkCount } = addDocumentToIndex(
        col.id,
        cleanFilename,
        text,
        col.chunkSize,
        col.chunkOverlap
      );

      updateDb((d) => {
        const target = d.ragCollections.find((c) => c.id === col.id);
        if (target) {
          target.documents.push({
            id: documentId,
            filename: cleanFilename,
            format,
            charCount: text.length,
            chunkCount,
            addedAt: new Date().toISOString(),
          });
          target.documentCount = target.documents.length;
          target.chunkCount += chunkCount;
          target.updatedAt = new Date().toISOString();
        }
      });

      appendLog('success', 'Document Q&A', `Indexed "${cleanFilename}" into "${col.name}" (${chunkCount} searchable passages).`);
      res.status(201).json({ documentId, filename: cleanFilename, format, chunkCount, charCount: text.length });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to process document.' });
    }
  });

  app.post('/api/rag/collections/:id/query', (req, res) => {
    try {
      const { query, topK } = req.body as { query?: string; topK?: number };
      if (!query?.trim()) {
        res.status(400).json({ error: 'Please enter a question to search.' });
        return;
      }
      const hits = searchCollection(req.params.id, query.trim(), Number(topK ?? 4));
      const answer = synthesizeGroundedAnswer(query.trim(), hits);
      res.json({ query: query.trim(), answer, sources: hits });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Search failed.' });
    }
  });

  app.post('/api/rag/collections/:id/evaluate', (req, res) => {
    try {
      const { cases, topK } = req.body as {
        cases?: Array<{ query: string; expectedTerm: string }>;
        topK?: number;
      };
      if (!cases || cases.length === 0) {
        res.status(400).json({ error: 'Provide at least one test question and expected keyword.' });
        return;
      }
      const result = evaluateRetrieval(req.params.id, cases, Number(topK ?? 3));
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Retrieval evaluation failed.' });
    }
  });

  app.delete('/api/rag/collections/:id', (req, res) => {
    deleteVectorIndex(req.params.id);
    updateDb((d) => {
      d.ragCollections = d.ragCollections.filter((c) => c.id !== req.params.id);
    });
    res.json({ ok: true });
  });

  // --- Multimodal Asset Log ---
  app.post('/api/multimodal/assets', (req, res) => {
    try {
      const { modality, name, mimeType, sizeBytes, summary, metadata } = req.body as {
        modality: 'image' | 'audio';
        name: string;
        mimeType: string;
        sizeBytes: number;
        summary: string;
        metadata: Record<string, string | number>;
      };
      const record = {
        id: crypto.randomUUID(),
        modality,
        name,
        mimeType,
        sizeBytes,
        summary,
        metadata,
        createdAt: new Date().toISOString(),
      };
      updateDb((d) => {
        d.multimodalAssets.unshift(record);
        if (d.multimodalAssets.length > 50) d.multimodalAssets = d.multimodalAssets.slice(0, 50);
      });
      appendLog('info', 'Multimodal', `Analyzed ${modality} asset "${name}".`);
      res.status(201).json(record);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to log multimodal analysis.' });
    }
  });

  // --- Model Deployment & Live Local API ---
  app.post('/api/deployments', (req, res) => {
    try {
      const { modelId } = req.body as { modelId?: string };
      const db = readDb();
      const modelRec = db.models.find((m) => m.id === modelId);
      if (!modelRec) {
        res.status(404).json({ error: 'Model not found.' });
        return;
      }
      const id = crypto.randomUUID().slice(0, 8);
      const deployment = {
        id,
        modelId: modelRec.id,
        modelName: modelRec.name,
        endpointPath: `/api/v1/models/${id}/generate`,
        status: 'active' as const,
        requestCount: 0,
        avgLatencyMs: 0,
        createdAt: new Date().toISOString(),
      };
      updateDb((d) => {
        d.deployments.unshift(deployment);
      });
      appendLog('success', 'Deployment', `Published live API endpoint ${deployment.endpointPath} for "${modelRec.name}".`);
      res.status(201).json(deployment);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Deployment failed.' });
    }
  });

  app.patch('/api/deployments/:id', (req, res) => {
    const { status } = req.body as { status?: 'active' | 'paused' };
    let updated = null;
    updateDb((d) => {
      const dep = d.deployments.find((item) => item.id === req.params.id);
      if (dep && (status === 'active' || status === 'paused')) {
        dep.status = status;
        updated = dep;
      }
    });
    if (!updated) {
      res.status(404).json({ error: 'Deployment not found.' });
      return;
    }
    res.json(updated);
  });

  app.delete('/api/deployments/:id', (req, res) => {
    updateDb((d) => {
      d.deployments = d.deployments.filter((item) => item.id !== req.params.id);
    });
    res.json({ ok: true });
  });

  // Live deployed model inference API endpoint
  app.post('/api/v1/models/:deploymentId/generate', (req, res) => {
    try {
      const db = readDb();
      const dep = db.deployments.find((item) => item.id === req.params.deploymentId);
      if (!dep) {
        res.status(404).json({ error: 'Deployment endpoint not found.' });
        return;
      }
      if (dep.status !== 'active') {
        res.status(503).json({ error: 'This deployment endpoint is currently paused.' });
        return;
      }
      const modelRec = db.models.find((m) => m.id === dep.modelId);
      if (!modelRec) {
        res.status(404).json({ error: 'Backing model checkpoint no longer exists.' });
        return;
      }
      const { prompt, max_tokens, temperature, top_k } = req.body as {
        prompt?: string;
        max_tokens?: number;
        temperature?: number;
        top_k?: number;
      };

      const ckpt = loadCheckpoint(modelRec.checkpointFile);
      const { model, tokenizer } = GPTModel.deserialize(ckpt);
      const gen = model.generate(
        tokenizer,
        prompt ?? 'Nexora',
        Math.max(4, Math.min(160, Number(max_tokens ?? 40))),
        Math.max(0.1, Math.min(2.0, Number(temperature ?? 0.8))),
        Math.max(1, Math.min(40, Number(top_k ?? 10)))
      );

      updateDb((d) => {
        const target = d.deployments.find((item) => item.id === dep.id);
        if (target) {
          const prevTotal = target.avgLatencyMs * target.requestCount;
          target.requestCount += 1;
          target.avgLatencyMs = Number(((prevTotal + gen.latencyMs) / target.requestCount).toFixed(2));
          target.lastCalledAt = new Date().toISOString();
        }
      });

      appendLog('info', 'API', `Endpoint ${dep.endpointPath} served ${gen.tokensGenerated} tokens in ${gen.latencyMs.toFixed(1)} ms.`);

      res.json({
        deployment_id: dep.id,
        model: modelRec.name,
        prompt: prompt ?? 'Nexora',
        generated_text: gen.generatedPart,
        full_text: gen.text,
        tokens_generated: gen.tokensGenerated,
        latency_ms: Number(gen.latencyMs.toFixed(2)),
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Inference request failed.' });
    }
  });

  // --- Secure Credentials Vault ---
  app.get('/api/credentials', (_req, res) => {
    res.json(readCredentials());
  });

  app.post('/api/credentials', (req, res) => {
    const { provider, label, secretValue } = req.body as {
      provider?: string;
      label?: string;
      secretValue?: string;
    };
    if (!provider?.trim() || !label?.trim() || !secretValue) {
      res.status(400).json({ error: 'Provider, label, and credential value are required.' });
      return;
    }
    const check = validateCredentialFormat(provider, secretValue);
    if (!check.valid) {
      res.status(400).json({ error: check.reason });
      return;
    }
    const saved = saveCredential(provider, label, secretValue);
    // Never log the credential value
    appendLog('info', 'Security', `Stored masked credential "${saved.label}" for ${saved.provider}.`);
    res.status(201).json(saved);
  });

  app.delete('/api/credentials/:id', (req, res) => {
    const deleted = deleteCredential(req.params.id);
    if (!deleted) {
      res.status(404).json({ error: 'Credential not found.' });
      return;
    }
    appendLog('info', 'Security', 'Removed a stored credential from the local vault.');
    res.json({ ok: true });
  });

  return app;
}

async function startServer() {
  const app = createApp();
  const port = Number(process.env.PORT ?? 3000);

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`Nexora AI Lab server listening on http://0.0.0.0:${port}`);
  });
}

// Only bind HTTP port when executed directly as entrypoint (not when imported by unit tests)
const isDirectRun =
  process.argv[1] && (process.argv[1].endsWith('server.ts') || process.argv[1].endsWith('server.js'));
if (isDirectRun) {
  void startServer();
}
