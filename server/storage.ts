import fs from 'fs';
import path from 'path';
import crypto from 'crypto';

export const DATA_DIR = path.resolve(process.cwd(), 'data');
export const DATASETS_DIR = path.join(DATA_DIR, 'datasets');
export const CHECKPOINTS_DIR = path.join(DATA_DIR, 'checkpoints');
export const VECTORS_DIR = path.join(DATA_DIR, 'vectors');
export const EXPERIMENTS_DIR = path.join(DATA_DIR, 'experiments');
export const DB_PATH = path.join(DATA_DIR, 'db.json');
export const CREDS_PATH = path.join(DATA_DIR, '.credentials.json');

export interface DatasetRecord {
  id: string;
  name: string;
  filename: string;
  format: 'txt' | 'csv' | 'json';
  sizeBytes: number;
  charCount: number;
  wordCount: number;
  lineCount: number;
  preview: string;
  createdAt: string;
}

export interface TokenizerConfig {
  mode: 'char' | 'word' | 'bpe';
  vocabSize: number;
  actualVocabSize: number;
  mergesCount: number;
}

export interface ModelConfig {
  architecture: 'gpt-decoder' | 'gpt-compact' | 'gpt-custom';
  dModel: number;
  nLayers: number;
  nHeads: number;
  blockSize: number;
  vocabSize: number;
  parameterCount: number;
}

export interface TrainingConfig {
  epochs: number;
  stepsPerEpoch: number;
  batchSize: number;
  learningRate: number;
  trainSplit: number;
}

export interface ModelRecord {
  id: string;
  name: string;
  kind: 'base' | 'fine-tuned' | 'quantized' | 'pruned' | 'distilled';
  parentModelId?: string;
  datasetId: string;
  datasetName: string;
  tokenizer: TokenizerConfig;
  config: ModelConfig;
  trainingConfig: TrainingConfig;
  status: 'ready' | 'training' | 'failed' | 'stopped';
  finalLoss: number | null;
  finalValLoss: number | null;
  perplexity: number | null;
  checkpointFile: string;
  sizeBytes: number;
  epochsCompleted: number;
  createdAt: string;
  updatedAt: string;
}

export interface TrainingStepMetric {
  step: number;
  epoch: number;
  trainLoss: number;
  valLoss: number | null;
  tokensPerSec: number;
  timestamp: string;
}

export interface TrainingRunRecord {
  id: string;
  modelId: string;
  modelName: string;
  runType: 'scratch' | 'fine-tune' | 'distill';
  method?: 'full' | 'lora-adapter' | 'qlora-4bit';
  datasetId: string;
  datasetName: string;
  status: 'running' | 'completed' | 'stopped' | 'failed';
  totalSteps: number;
  currentStep: number;
  totalEpochs: number;
  currentEpoch: number;
  metrics: TrainingStepMetric[];
  errorMessage?: string;
  startedAt: string;
  completedAt?: string;
}

export interface EvaluationRecord {
  id: string;
  modelId: string;
  modelName: string;
  datasetId: string;
  datasetName: string;
  valLoss: number;
  perplexity: number;
  rouge1Score: number;
  bleu1Score: number;
  avgLatencyMs: number;
  tokensPerSec: number;
  samplePrompt: string;
  sampleOutput: string;
  createdAt: string;
}

export interface OptimizationRecord {
  id: string;
  sourceModelId: string;
  sourceModelName: string;
  optimizedModelId: string;
  optimizedModelName: string;
  technique: 'quantize-8bit' | 'quantize-4bit' | 'prune-magnitude' | 'distill';
  originalSizeBytes: number;
  optimizedSizeBytes: number;
  sizeReductionPct: number;
  sparsityPct: number;
  reconstructionRmse: number;
  originalPerplexity: number;
  optimizedPerplexity: number;
  speedupFactor: number;
  createdAt: string;
}

export interface RagCollectionRecord {
  id: string;
  name: string;
  chunkSize: number;
  chunkOverlap: number;
  documentCount: number;
  chunkCount: number;
  documents: Array<{
    id: string;
    filename: string;
    format: 'pdf' | 'txt' | 'csv';
    charCount: number;
    chunkCount: number;
    addedAt: string;
  }>;
  createdAt: string;
  updatedAt: string;
}

export interface DeploymentRecord {
  id: string;
  modelId: string;
  modelName: string;
  endpointPath: string;
  status: 'active' | 'paused';
  requestCount: number;
  avgLatencyMs: number;
  lastCalledAt?: string;
  createdAt: string;
}

export interface MultimodalAssetRecord {
  id: string;
  modality: 'image' | 'audio';
  name: string;
  mimeType: string;
  sizeBytes: number;
  summary: string;
  metadata: Record<string, string | number>;
  createdAt: string;
}

export interface SystemLogRecord {
  id: string;
  level: 'info' | 'success' | 'warning' | 'error';
  area: string;
  message: string;
  timestamp: string;
}

export interface DatabaseSchema {
  datasets: DatasetRecord[];
  models: ModelRecord[];
  trainingRuns: TrainingRunRecord[];
  evaluations: EvaluationRecord[];
  optimizations: OptimizationRecord[];
  ragCollections: RagCollectionRecord[];
  deployments: DeploymentRecord[];
  multimodalAssets: MultimodalAssetRecord[];
  logs: SystemLogRecord[];
}

export interface StoredCredential {
  id: string;
  provider: string;
  label: string;
  maskedValue: string;
  secretValue: string;
  createdAt: string;
}

function ensureDirectories() {
  for (const dir of [DATA_DIR, DATASETS_DIR, CHECKPOINTS_DIR, VECTORS_DIR, EXPERIMENTS_DIR]) {
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
  }
}

const DEFAULT_DB: DatabaseSchema = {
  datasets: [],
  models: [],
  trainingRuns: [],
  evaluations: [],
  optimizations: [],
  ragCollections: [],
  deployments: [],
  multimodalAssets: [],
  logs: [],
};

export function readDb(): DatabaseSchema {
  ensureDirectories();
  if (!fs.existsSync(DB_PATH)) {
    writeDb(DEFAULT_DB);
    return structuredClone(DEFAULT_DB);
  }
  try {
    const raw = fs.readFileSync(DB_PATH, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<DatabaseSchema>;
    return {
      datasets: parsed.datasets ?? [],
      models: parsed.models ?? [],
      trainingRuns: parsed.trainingRuns ?? [],
      evaluations: parsed.evaluations ?? [],
      optimizations: parsed.optimizations ?? [],
      ragCollections: parsed.ragCollections ?? [],
      deployments: parsed.deployments ?? [],
      multimodalAssets: parsed.multimodalAssets ?? [],
      logs: parsed.logs ?? [],
    };
  } catch {
    return structuredClone(DEFAULT_DB);
  }
}

export function writeDb(db: DatabaseSchema): void {
  ensureDirectories();
  const tmpPath = `${DB_PATH}.${crypto.randomBytes(4).toString('hex')}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(db, null, 2), 'utf-8');
  fs.renameSync(tmpPath, DB_PATH);
}

export function updateDb(mutator: (db: DatabaseSchema) => void): DatabaseSchema {
  const db = readDb();
  mutator(db);
  writeDb(db);
  return db;
}

export function appendLog(
  level: SystemLogRecord['level'],
  area: string,
  message: string
): SystemLogRecord {
  const entry: SystemLogRecord = {
    id: crypto.randomUUID(),
    level,
    area,
    message,
    timestamp: new Date().toISOString(),
  };
  updateDb((db) => {
    db.logs.unshift(entry);
    if (db.logs.length > 250) {
      db.logs = db.logs.slice(0, 250);
    }
  });
  return entry;
}

export function maskSecret(value: string): string {
  const trimmed = value.trim();
  if (trimmed.length <= 6) {
    return '••••••';
  }
  return `${trimmed.slice(0, 3)}${'•'.repeat(Math.min(12, trimmed.length - 6))}${trimmed.slice(-3)}`;
}

export function readCredentials(): Array<Omit<StoredCredential, 'secretValue'>> {
  ensureDirectories();
  if (!fs.existsSync(CREDS_PATH)) {
    return [];
  }
  try {
    const raw = fs.readFileSync(CREDS_PATH, 'utf-8');
    const list = JSON.parse(raw) as StoredCredential[];
    return list.map(({ secretValue: _omit, ...safe }) => safe);
  } catch {
    return [];
  }
}

export function saveCredential(provider: string, label: string, secretValue: string): Omit<StoredCredential, 'secretValue'> {
  ensureDirectories();
  let existing: StoredCredential[] = [];
  if (fs.existsSync(CREDS_PATH)) {
    try {
      existing = JSON.parse(fs.readFileSync(CREDS_PATH, 'utf-8')) as StoredCredential[];
    } catch {
      existing = [];
    }
  }
  const cleanSecret = secretValue.trim();
  const item: StoredCredential = {
    id: crypto.randomUUID(),
    provider: provider.trim(),
    label: label.trim(),
    maskedValue: maskSecret(cleanSecret),
    secretValue: cleanSecret,
    createdAt: new Date().toISOString(),
  };
  existing.push(item);
  const tmp = `${CREDS_PATH}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(existing, null, 2), 'utf-8');
  fs.renameSync(tmp, CREDS_PATH);
  const { secretValue: _omit, ...safe } = item;
  return safe;
}

export function deleteCredential(id: string): boolean {
  ensureDirectories();
  if (!fs.existsSync(CREDS_PATH)) {
    return false;
  }
  const existing = JSON.parse(fs.readFileSync(CREDS_PATH, 'utf-8')) as StoredCredential[];
  const next = existing.filter((c) => c.id !== id);
  if (next.length === existing.length) {
    return false;
  }
  const tmp = `${CREDS_PATH}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(next, null, 2), 'utf-8');
  fs.renameSync(tmp, CREDS_PATH);
  return true;
}

export function validateCredentialFormat(provider: string, secretValue: string): { valid: boolean; reason?: string } {
  const trimmed = secretValue.trim();
  if (trimmed.length < 8) {
    return { valid: false, reason: 'Credential must be at least 8 characters long.' };
  }
  if (/\s/.test(trimmed)) {
    return { valid: false, reason: 'Credential cannot contain spaces or line breaks.' };
  }
  if (provider.toLowerCase().includes('hugging') && !trimmed.startsWith('hf_')) {
    return { valid: false, reason: 'Hugging Face tokens typically begin with "hf_".' };
  }
  return { valid: true };
}
