export type NavSectionId =
  | 'overview'
  | 'wizard'
  | 'datasets'
  | 'tokenizer'
  | 'training'
  | 'fine-tuning'
  | 'rag'
  | 'multimodal'
  | 'evaluation'
  | 'optimization'
  | 'playground'
  | 'deployment'
  | 'experiments'
  | 'settings';

export interface SystemStatus {
  status: string;
  platform: string;
  nodeVersion: string;
  cpuModel: string;
  cpuCores: number;
  cpuLoad1m: number;
  memoryTotalMb: number;
  memoryUsedMb: number;
  memoryUsagePct: number;
  processRssMb: number;
  accelerator: string;
  uptimeSec: number;
  counts: {
    models: number;
    trainingNow: number;
    completedExperiments: number;
    datasets: number;
    totalEpochs: number;
    ragCollections: number;
    deployments: number;
  };
}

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

export interface ModelRecord {
  id: string;
  name: string;
  kind: 'base' | 'fine-tuned' | 'quantized' | 'pruned' | 'distilled';
  parentModelId?: string;
  datasetId: string;
  datasetName: string;
  tokenizer: {
    mode: 'char' | 'word' | 'bpe';
    vocabSize: number;
    actualVocabSize: number;
    mergesCount: number;
  };
  config: {
    architecture: 'gpt-decoder' | 'gpt-compact' | 'gpt-custom';
    dModel: number;
    nLayers: number;
    nHeads: number;
    blockSize: number;
    vocabSize: number;
    parameterCount: number;
  };
  trainingConfig: {
    epochs: number;
    stepsPerEpoch: number;
    batchSize: number;
    learningRate: number;
    trainSplit: number;
  };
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

export interface StoredCredentialSafe {
  id: string;
  provider: string;
  label: string;
  maskedValue: string;
  createdAt: string;
}

export interface AppStateSnapshot {
  datasets: DatasetRecord[];
  models: ModelRecord[];
  trainingRuns: TrainingRunRecord[];
  evaluations: EvaluationRecord[];
  optimizations: OptimizationRecord[];
  ragCollections: RagCollectionRecord[];
  deployments: DeploymentRecord[];
  multimodalAssets: MultimodalAssetRecord[];
  logs: SystemLogRecord[];
  credentials: StoredCredentialSafe[];
}
