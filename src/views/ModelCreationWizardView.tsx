import { useState } from 'react';
import { Check, ChevronLeft, ChevronRight, Download, Play, Rocket, Square } from 'lucide-react';
import { AppStateSnapshot, NavSectionId } from '../types';
import { LossCurveChart } from '../components/Charts';

interface ModelCreationWizardViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
  onNavigate: (section: NavSectionId) => void;
}

const STEPS = [
  'Model Style',
  'Training Data',
  'Text Splitting',
  'Model Size',
  'Training Pace',
  'Start Run',
  'Live Progress',
  'Check Quality',
  'Save Checkpoint',
  'Publish API',
];

export function ModelCreationWizardView({
  state,
  onRefresh,
  onNavigate,
}: ModelCreationWizardViewProps) {
  const [step, setStep] = useState(1);
  const [modelName, setModelName] = useState('Nexora Custom Model');
  const [architecture, setArchitecture] = useState<'gpt-compact' | 'gpt-decoder' | 'gpt-custom'>('gpt-decoder');
  const [datasetId, setDatasetId] = useState<string>(state.datasets[0]?.id ?? '');
  const [tokenizerMode, setTokenizerMode] = useState<'char' | 'word' | 'bpe'>('char');
  const [targetVocabSize, setTargetVocabSize] = useState(128);
  const [dModel, setDModel] = useState(24);
  const [nLayers, setNLayers] = useState(2);
  const [nHeads, setNHeads] = useState(2);
  const [blockSize, setBlockSize] = useState(16);
  const [epochs, setEpochs] = useState(8);
  const [batchSize, setBatchSize] = useState(4);
  const [learningRate, setLearningRate] = useState(0.008);
  const [trainSplit, setTrainSplit] = useState(0.85);

  const [createdIds, setCreatedIds] = useState<{ modelId: string; runId: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [evalOutput, setEvalOutput] = useState<{
    valLoss: number;
    perplexity: number;
    tokensPerSec: number;
    sampleOutput: string;
  } | null>(null);
  const [deployedEndpoint, setDeployedEndpoint] = useState<string | null>(null);

  const activeRun = createdIds
    ? state.trainingRuns.find((r) => r.id === createdIds.runId) ?? null
    : null;
  const activeModel = createdIds
    ? state.models.find((m) => m.id === createdIds.modelId) ?? null
    : null;

  const applyPreset = (arch: 'gpt-compact' | 'gpt-decoder' | 'gpt-custom') => {
    setArchitecture(arch);
    if (arch === 'gpt-compact') {
      setDModel(16);
      setNLayers(1);
      setNHeads(2);
      setBlockSize(12);
    } else if (arch === 'gpt-decoder') {
      setDModel(24);
      setNLayers(2);
      setNHeads(2);
      setBlockSize(16);
    } else {
      setDModel(32);
      setNLayers(3);
      setNHeads(4);
      setBlockSize(20);
    }
  };

  const handleLoadStarterDataset = async () => {
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/datasets/starter', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key: 'handbook' }),
      });
      const ds = await res.json();
      if (!res.ok) throw new Error(ds.error || 'Could not load starter dataset.');
      await onRefresh();
      setDatasetId(ds.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load sample.');
    } finally {
      setBusy(false);
    }
  };

  const validateAndNext = () => {
    setError(null);
    if (step === 1 && !modelName.trim()) {
      setError('Please enter a name for your model.');
      return;
    }
    if (step === 2 && !datasetId) {
      setError('Please select a dataset or load the sample text first.');
      return;
    }
    if (step === 4 && dModel % nHeads !== 0) {
      setError(`Memory size (${dModel}) must divide evenly by attention heads (${nHeads}).`);
      return;
    }
    setStep((s) => Math.min(10, s + 1));
  };

  const handleStartTraining = async () => {
    setError(null);
    if (!datasetId) {
      setError('Select a dataset in Step 2 first.');
      return;
    }
    setBusy(true);
    try {
      const res = await fetch('/api/training/scratch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelName,
          architecture,
          datasetId,
          tokenizerMode,
          targetVocabSize,
          dModel,
          nLayers,
          nHeads,
          blockSize,
          epochs,
          batchSize,
          learningRate,
          trainSplit,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to start training.');
      setCreatedIds({ modelId: data.modelId, runId: data.runId });
      await onRefresh();
      setStep(7);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not start training.');
    } finally {
      setBusy(false);
    }
  };

  const handleStopRun = async () => {
    if (!createdIds) return;
    await fetch(`/api/training/${createdIds.runId}/stop`, { method: 'POST' });
    await onRefresh();
  };

  const handleEvaluate = async () => {
    if (!createdIds) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: createdIds.modelId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Evaluation failed.');
      setEvalOutput(data);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleDeploy = async () => {
    if (!createdIds) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/deployments', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: createdIds.modelId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Deployment failed.');
      setDeployedEndpoint(data.endpointPath);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deployment failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Model Creation Studio
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          A clear 10-step guide to build, train, check, and publish your own model.
        </p>
      </div>

      {/* 10-Step Progress Bar */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 lg:grid-cols-10">
        {STEPS.map((label, idx) => {
          const num = idx + 1;
          const isCurrent = step === num;
          const isDone = step > num;
          return (
            <button
              key={label}
              type="button"
              onClick={() => {
                if (num <= 6 || createdIds) setStep(num);
              }}
              className={`rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${
                isCurrent
                  ? 'border-[#16C784] bg-[#16C784]/15 text-[#F1F5F9]'
                  : isDone
                    ? 'border-[#26343C] bg-[#111820] text-[#16C784]'
                    : 'border-[#26343C] bg-[#080B0F] text-[#A7B0BB]'
              }`}
            >
              <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                <span>{num}</span>
                {isDone && <Check className="h-3 w-3" />}
              </div>
              <div className="mt-0.5 truncate font-medium">{label}</div>
            </button>
          );
        })}
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Step Content Card */}
      <div className="rounded-xl border border-[#26343C] bg-[#111820] p-6">
        {step === 1 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 1: Choose Model Architecture
            </h2>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">Model Name</label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="w-full max-w-md rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9] focus:border-[#16C784] focus:outline-none"
              />
            </div>
            <div className="grid gap-4 md:grid-cols-3">
              {[
                {
                  id: 'gpt-compact' as const,
                  title: 'Compact Fast',
                  desc: '1 layer, fast training in seconds. Great for short notes and quick tests.',
                },
                {
                  id: 'gpt-decoder' as const,
                  title: 'Balanced Standard',
                  desc: '2 layers with multi-head attention. Best balance of speed and text quality.',
                },
                {
                  id: 'gpt-custom' as const,
                  title: 'Deep Custom',
                  desc: '3 layers and wider memory for richer phrasing on larger text files.',
                },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => applyPreset(opt.id)}
                  className={`rounded-lg border p-4 text-left transition-colors ${
                    architecture === opt.id
                      ? 'border-[#16C784] bg-[#16C784]/10'
                      : 'border-[#26343C] bg-[#080B0F] hover:border-[#268BFF]'
                  }`}
                >
                  <div className="font-semibold text-[#F1F5F9]">{opt.title}</div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#A7B0BB]">{opt.desc}</p>
                </button>
              ))}
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
                Step 2: Select Training Dataset
              </h2>
              <button
                type="button"
                disabled={busy}
                onClick={handleLoadStarterDataset}
                className="rounded-lg border border-[#26343C] bg-[#080B0F] px-3.5 py-2 text-xs font-medium text-[#16C784] hover:border-[#16C784]"
              >
                Load Sample Handbook Text
              </button>
            </div>
            {state.datasets.length === 0 ? (
              <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-6 text-sm text-[#A7B0BB]">
                No datasets available yet. Click Load Sample Handbook Text above or add one in
                Dataset Management.
              </div>
            ) : (
              <div className="grid gap-3 sm:grid-cols-2">
                {state.datasets.map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => setDatasetId(ds.id)}
                    className={`rounded-lg border p-4 text-left transition-colors ${
                      datasetId === ds.id
                        ? 'border-[#16C784] bg-[#16C784]/10'
                        : 'border-[#26343C] bg-[#080B0F] hover:border-[#268BFF]'
                    }`}
                  >
                    <div className="font-medium text-[#F1F5F9]">{ds.name}</div>
                    <div className="mt-1 text-xs text-[#A7B0BB] tabular-nums">
                      {ds.wordCount.toLocaleString()} words · {ds.lineCount} lines
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {step === 3 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 3: Configure Text Splitting (Tokenizer)
            </h2>
            <div className="grid gap-4 md:grid-cols-3">
              {[
                {
                  id: 'char' as const,
                  title: 'Character-by-Character',
                  desc: 'Simple and reliable for small datasets. Learns spelling and punctuation cleanly.',
                },
                {
                  id: 'bpe' as const,
                  title: 'Smart Subwords (BPE)',
                  desc: 'Groups common letter pairs together so sequences run faster.',
                },
                {
                  id: 'word' as const,
                  title: 'Whole Words',
                  desc: 'Treats each word as a single token. Best when dataset has repeated phrases.',
                },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setTokenizerMode(opt.id)}
                  className={`rounded-lg border p-4 text-left transition-colors ${
                    tokenizerMode === opt.id
                      ? 'border-[#16C784] bg-[#16C784]/10'
                      : 'border-[#26343C] bg-[#080B0F] hover:border-[#268BFF]'
                  }`}
                >
                  <div className="font-semibold text-[#F1F5F9]">{opt.title}</div>
                  <p className="mt-1 text-xs text-[#A7B0BB]">{opt.desc}</p>
                </button>
              ))}
            </div>
            {tokenizerMode !== 'char' && (
              <div className="max-w-sm">
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Max Vocabulary Pieces</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{targetVocabSize}</span>
                </div>
                <input
                  type="range"
                  min={48}
                  max={512}
                  step={16}
                  value={targetVocabSize}
                  onChange={(e) => setTargetVocabSize(Number(e.target.value))}
                  className="w-full accent-[#16C784]"
                />
              </div>
            )}
          </div>
        )}

        {step === 4 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 4: Configure Model Size
            </h2>
            <div className="grid gap-5 sm:grid-cols-2">
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Memory Width (Embedding Size)</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{dModel}</span>
                </div>
                <select
                  value={dModel}
                  onChange={(e) => setDModel(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
                >
                  <option value={16}>16 (Very fast)</option>
                  <option value={24}>24 (Balanced)</option>
                  <option value={32}>32 (Rich detail)</option>
                  <option value={48}>48 (Larger CPU load)</option>
                </select>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Thinking Layers</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{nLayers}</span>
                </div>
                <select
                  value={nLayers}
                  onChange={(e) => setNLayers(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
                >
                  <option value={1}>1 Layer</option>
                  <option value={2}>2 Layers</option>
                  <option value={3}>3 Layers</option>
                  <option value={4}>4 Layers</option>
                </select>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Focus Heads</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{nHeads}</span>
                </div>
                <select
                  value={nHeads}
                  onChange={(e) => setNHeads(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
                >
                  <option value={1}>1 Head</option>
                  <option value={2}>2 Heads</option>
                  <option value={4}>4 Heads</option>
                </select>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Context Window (Pieces Remembered)</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{blockSize}</span>
                </div>
                <input
                  type="range"
                  min={8}
                  max={32}
                  step={2}
                  value={blockSize}
                  onChange={(e) => setBlockSize(Number(e.target.value))}
                  className="w-full accent-[#16C784]"
                />
              </div>
            </div>
          </div>
        )}

        {step === 5 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 5: Configure Training Pace
            </h2>
            <div className="grid gap-5 sm:grid-cols-2">
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Training Rounds (Epochs)</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{epochs}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={25}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full accent-[#16C784]"
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Examples Per Update (Batch Size)</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{batchSize}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={12}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full accent-[#16C784]"
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Learning Speed</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">{learningRate}</span>
                </div>
                <select
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
                >
                  <option value={0.003}>0.003 (Careful)</option>
                  <option value={0.008}>0.008 (Balanced)</option>
                  <option value={0.015}>0.015 (Fast)</option>
                </select>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                  <span>Train / Validation Split</span>
                  <span className="font-mono tabular-nums text-[#F1F5F9]">
                    {Math.round(trainSplit * 100)}% / {Math.round((1 - trainSplit) * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={0.95}
                  step={0.05}
                  value={trainSplit}
                  onChange={(e) => setTrainSplit(Number(e.target.value))}
                  className="w-full accent-[#268BFF]"
                />
              </div>
            </div>
          </div>
        )}

        {step === 6 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 6: Review & Start Training
            </h2>
            <div className="grid gap-3 rounded-lg border border-[#26343C] bg-[#080B0F] p-4 text-sm sm:grid-cols-2">
              <div>
                <span className="text-[#A7B0BB]">Model Name: </span>
                <span className="font-medium text-[#F1F5F9]">{modelName}</span>
              </div>
              <div>
                <span className="text-[#A7B0BB]">Style: </span>
                <span className="font-medium text-[#F1F5F9]">{architecture}</span>
              </div>
              <div>
                <span className="text-[#A7B0BB]">Text Splitting: </span>
                <span className="font-medium text-[#F1F5F9]">{tokenizerMode}</span>
              </div>
              <div>
                <span className="text-[#A7B0BB]">Size: </span>
                <span className="font-mono text-[#F1F5F9]">
                  {nLayers} layers · {dModel} dim · {nHeads} heads
                </span>
              </div>
              <div>
                <span className="text-[#A7B0BB]">Training Rounds: </span>
                <span className="font-mono text-[#F1F5F9]">{epochs} rounds</span>
              </div>
              <div>
                <span className="text-[#A7B0BB]">Learning Speed: </span>
                <span className="font-mono text-[#F1F5F9]">{learningRate}</span>
              </div>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={handleStartTraining}
              className="inline-flex items-center gap-2 rounded-lg bg-[#16C784] px-5 py-3 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {busy ? 'Starting Training...' : 'Start Real Training Run'}
            </button>
          </div>
        )}

        {step === 7 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
                  Step 7: Live Training Progress
                </h2>
                <p className="text-xs text-[#A7B0BB]">
                  {activeRun
                    ? `Status: ${activeRun.status} · Step ${activeRun.currentStep} of ${activeRun.totalSteps} · Round ${activeRun.currentEpoch}/${activeRun.totalEpochs}`
                    : 'Waiting for training metrics...'}
                </p>
              </div>
              {activeRun?.status === 'running' && (
                <button
                  type="button"
                  onClick={handleStopRun}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs font-medium text-red-300"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop Early
                </button>
              )}
            </div>
            <LossCurveChart metrics={activeRun?.metrics ?? []} />
            {activeRun?.status === 'completed' && (
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => setStep(8)}
                  className="rounded-lg bg-[#16C784] px-4 py-2 text-xs font-semibold text-[#080B0F]"
                >
                  Continue to Quality Check
                </button>
              </div>
            )}
          </div>
        )}

        {step === 8 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 8: Evaluate Model Quality
            </h2>
            <p className="text-sm text-[#A7B0BB]">
              Measure validation loss, perplexity, speed, and a real sample generation on held-out
              text.
            </p>
            <button
              type="button"
              disabled={busy || !createdIds}
              onClick={handleEvaluate}
              className="rounded-lg bg-[#268BFF] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#3a96ff] disabled:opacity-50"
            >
              {busy ? 'Evaluating...' : 'Run Evaluation Now'}
            </button>
            {evalOutput && (
              <div className="space-y-3 rounded-lg border border-[#26343C] bg-[#080B0F] p-4">
                <div className="grid grid-cols-3 gap-4 font-mono text-sm tabular-nums">
                  <div>
                    <div className="text-xs text-[#A7B0BB]">Validation Loss</div>
                    <div className="font-semibold text-[#F1F5F9]">{evalOutput.valLoss}</div>
                  </div>
                  <div>
                    <div className="text-xs text-[#A7B0BB]">Perplexity</div>
                    <div className="font-semibold text-[#16C784]">{evalOutput.perplexity}</div>
                  </div>
                  <div>
                    <div className="text-xs text-[#A7B0BB]">Speed</div>
                    <div className="font-semibold text-[#268BFF]">{evalOutput.tokensPerSec} tok/s</div>
                  </div>
                </div>
                <div className="border-t border-[#26343C] pt-3 font-mono text-xs text-[#A7B0BB]">
                  Sample Output: <span className="text-[#F1F5F9]">{evalOutput.sampleOutput}</span>
                </div>
              </div>
            )}
          </div>
        )}

        {step === 9 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 9: Saved Checkpoint
            </h2>
            {activeModel ? (
              <div className="space-y-4 rounded-lg border border-[#26343C] bg-[#080B0F] p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="font-semibold text-[#F1F5F9]">{activeModel.name}</div>
                    <div className="mt-1 text-xs text-[#A7B0BB] tabular-nums">
                      {activeModel.config.parameterCount.toLocaleString()} parameters ·{' '}
                      {(activeModel.sizeBytes / 1024).toFixed(1)} KB · File:{' '}
                      {activeModel.checkpointFile}
                    </div>
                  </div>
                  <a
                    href={`/api/models/${activeModel.id}/export`}
                    download
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#26343C] bg-[#111820] px-3.5 py-2 text-xs font-medium text-[#F1F5F9] hover:border-[#16C784]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Checkpoint
                  </a>
                </div>
              </div>
            ) : (
              <p className="text-sm text-[#A7B0BB]">Train a model first to inspect its checkpoint.</p>
            )}
          </div>
        )}

        {step === 10 && (
          <div className="space-y-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Step 10: Export & Publish Local API
            </h2>
            <p className="text-sm text-[#A7B0BB]">
              Publish this trained model as a live local HTTP endpoint so you can test it in the API
              Playground or call it from your apps.
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={busy || !createdIds}
                onClick={handleDeploy}
                className="inline-flex items-center gap-2 rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
              >
                <Rocket className="h-4 w-4" />
                {busy ? 'Publishing...' : 'Publish Live Endpoint'}
              </button>
              <button
                type="button"
                onClick={() => onNavigate('playground')}
                className="rounded-lg border border-[#26343C] bg-[#080B0F] px-4 py-2.5 text-sm font-medium text-[#F1F5F9] hover:border-[#268BFF]"
              >
                Open API Playground
              </button>
            </div>
            {deployedEndpoint && (
              <div className="rounded-lg border border-[#16C784]/40 bg-[#16C784]/10 p-4 font-mono text-xs text-[#16C784]">
                Endpoint Active: POST {deployedEndpoint}
              </div>
            )}
          </div>
        )}

        {/* Footer Step Navigation */}
        <div className="mt-8 flex items-center justify-between border-t border-[#26343C] pt-4">
          <button
            type="button"
            disabled={step === 1}
            onClick={() => {
              setError(null);
              setStep((s) => Math.max(1, s - 1));
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-[#26343C] bg-[#080B0F] px-3.5 py-2 text-xs font-medium text-[#A7B0BB] hover:text-[#F1F5F9] disabled:opacity-40"
          >
            <ChevronLeft className="h-4 w-4" />
            Previous
          </button>

          {step < 6 && (
            <button
              type="button"
              onClick={validateAndNext}
              className="inline-flex items-center gap-1 rounded-lg bg-[#268BFF] px-4 py-2 text-xs font-semibold text-white hover:bg-[#3a96ff]"
            >
              Next Step
              <ChevronRight className="h-4 w-4" />
            </button>
          )}
          {step >= 7 && step < 10 && (
            <button
              type="button"
              disabled={!createdIds}
              onClick={() => setStep((s) => Math.min(10, s + 1))}
              className="inline-flex items-center gap-1 rounded-lg bg-[#268BFF] px-4 py-2 text-xs font-semibold text-white hover:bg-[#3a96ff] disabled:opacity-40"
            >
              Next Step
              <ChevronRight className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
