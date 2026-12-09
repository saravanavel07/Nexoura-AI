import { useState, type FormEvent } from 'react';
import { AppStateSnapshot } from '../types';
import { LossCurveChart } from '../components/Charts';

interface FineTuningViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function FineTuningView({ state, onRefresh }: FineTuningViewProps) {
  const readyModels = state.models.filter((m) => m.status === 'ready');
  const [baseModelId, setBaseModelId] = useState(readyModels[0]?.id ?? '');
  const [datasetId, setDatasetId] = useState(state.datasets[0]?.id ?? '');
  const [newModelName, setNewModelName] = useState('Nexora Tuned Model');
  const [method, setMethod] = useState<'lora-adapter' | 'full' | 'qlora-4bit'>('lora-adapter');
  const [epochs, setEpochs] = useState(6);
  const [batchSize, setBatchSize] = useState(4);
  const [learningRate, setLearningRate] = useState(0.006);
  const [loraRank, setLoraRank] = useState(4);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);

  // Base vs Tuned comparison
  const [comparePrompt, setComparePrompt] = useState('Nexora');
  const [tunedModelId, setTunedModelId] = useState(
    readyModels.find((m) => m.kind === 'fine-tuned')?.id ?? ''
  );
  const [compareResult, setCompareResult] = useState<{ base: string; tuned: string } | null>(null);
  const [comparing, setComparing] = useState(false);

  const selectedBaseId = baseModelId || readyModels[0]?.id || '';
  const selectedDatasetId = datasetId || state.datasets[0]?.id || '';
  const currentRun =
    state.trainingRuns.find((r) => r.id === activeRunId) ??
    state.trainingRuns.find((r) => r.runType === 'fine-tune') ??
    null;

  const handleStart = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!selectedBaseId || !selectedDatasetId) {
      setError('You need at least one trained base model and one dataset to fine-tune.');
      return;
    }
    setBusy(true);
    try {
      const res = await fetch('/api/training/fine-tune', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          baseModelId: selectedBaseId,
          newModelName,
          datasetId: selectedDatasetId,
          method,
          epochs,
          batchSize,
          learningRate,
          loraRank,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not start fine-tuning.');
      setActiveRunId(data.runId);
      setTunedModelId(data.modelId);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Fine-tuning failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleCompare = async () => {
    if (!selectedBaseId || !tunedModelId) return;
    setComparing(true);
    setError(null);
    try {
      const [resBase, resTuned] = await Promise.all([
        fetch(`/api/models/${selectedBaseId}/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: comparePrompt, maxTokens: 40, temperature: 0.7 }),
        }),
        fetch(`/api/models/${tunedModelId}/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: comparePrompt, maxTokens: 40, temperature: 0.7 }),
        }),
      ]);
      const dataBase = await resBase.json();
      const dataTuned = await resTuned.json();
      setCompareResult({
        base: dataBase.text ?? '',
        tuned: dataTuned.text ?? '',
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed.');
    } finally {
      setComparing(false);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Fine-Tuning Studio
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Adapt an existing trained model to new examples or writing styles using full updates or
          lightweight adapters.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleStart}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Configure Adaptation Run
          </h2>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Base Model</label>
            <select
              value={selectedBaseId}
              onChange={(e) => setBaseModelId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {readyModels.length === 0 && <option value="">No ready models yet</option>}
              {readyModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.kind})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">New Domain Dataset</label>
            <select
              value={selectedDatasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {state.datasets.length === 0 && <option value="">No datasets saved</option>}
              {state.datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.wordCount} words)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">New Tuned Model Name</label>
            <input
              type="text"
              value={newModelName}
              onChange={(e) => setNewModelName(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs text-[#A7B0BB]">Tuning Approach</label>
            <div className="grid grid-cols-3 gap-2">
              {[
                { id: 'lora-adapter' as const, label: 'Fast Adapter (LoRA)' },
                { id: 'qlora-4bit' as const, label: '4-Bit Adapter' },
                { id: 'full' as const, label: 'Full Update' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMethod(opt.id)}
                  className={`rounded-lg border px-2.5 py-2 text-xs font-medium ${
                    method === opt.id
                      ? 'border-[#16C784] bg-[#16C784]/15 text-[#16C784]'
                      : 'border-[#26343C] bg-[#080B0F] text-[#A7B0BB]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Rounds</span>
                <span className="font-mono text-[#F1F5F9]">{epochs}</span>
              </div>
              <input
                type="range"
                min={2}
                max={20}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full accent-[#16C784]"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Batch Size</span>
                <span className="font-mono text-[#F1F5F9]">{batchSize}</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full accent-[#268BFF]"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs text-[#A7B0BB]">Learning Speed</label>
              <select
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#F1F5F9]"
              >
                <option value={0.003}>0.003</option>
                <option value={0.006}>0.006</option>
                <option value={0.012}>0.012</option>
              </select>
            </div>
            {method !== 'full' && (
              <div>
                <label className="mb-1 block text-xs text-[#A7B0BB]">Adapter Size (Rank)</label>
                <select
                  value={loraRank}
                  onChange={(e) => setLoraRank(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#F1F5F9]"
                >
                  <option value={2}>Rank 2 (Tiny)</option>
                  <option value={4}>Rank 4 (Balanced)</option>
                  <option value={8}>Rank 8 (Expressive)</option>
                </select>
              </div>
            )}
          </div>

          <button
            type="submit"
            disabled={busy || readyModels.length === 0}
            className="w-full rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
          >
            {busy ? 'Starting Fine-Tuning...' : 'Start Fine-Tuning'}
          </button>
        </form>

        <div className="space-y-6 lg:col-span-7">
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Fine-Tuning Loss Curve
              </h2>
              <span className="text-xs text-[#A7B0BB]">
                {currentRun ? `${currentRun.modelName} · ${currentRun.status}` : 'Idle'}
              </span>
            </div>
            <LossCurveChart metrics={currentRun?.metrics ?? []} height={210} />
          </div>

          {/* Side-by-Side Comparison */}
          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Compare Base vs Fine-Tuned Output
            </h2>
            <div className="grid gap-3 sm:grid-cols-2">
              <select
                value={tunedModelId}
                onChange={(e) => setTunedModelId(e.target.value)}
                className="rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#F1F5F9]"
              >
                <option value="">Select fine-tuned model</option>
                {readyModels
                  .filter((m) => m.kind === 'fine-tuned')
                  .map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
              </select>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={comparePrompt}
                  onChange={(e) => setComparePrompt(e.target.value)}
                  placeholder="Test prompt..."
                  className="min-w-0 flex-1 rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#F1F5F9]"
                />
                <button
                  type="button"
                  disabled={comparing || !selectedBaseId || !tunedModelId}
                  onClick={handleCompare}
                  className="shrink-0 rounded-lg bg-[#268BFF] px-3.5 py-2 text-xs font-semibold text-white disabled:opacity-50"
                >
                  Compare
                </button>
              </div>
            </div>

            {compareResult && (
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-3">
                  <div className="mb-1 text-xs font-medium text-[#A7B0BB]">Base Model Output</div>
                  <p className="font-mono text-xs text-[#F1F5F9]">{compareResult.base}</p>
                </div>
                <div className="rounded-lg border border-[#16C784]/40 bg-[#080B0F] p-3">
                  <div className="mb-1 text-xs font-medium text-[#16C784]">
                    Fine-Tuned Model Output
                  </div>
                  <p className="font-mono text-xs text-[#F1F5F9]">{compareResult.tuned}</p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
