import { useState } from 'react';
import { Square, Sparkles, Trash2 } from 'lucide-react';
import { AppStateSnapshot } from '../types';
import { LossCurveChart } from '../components/Charts';

interface TrainingViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function TrainingView({ state, onRefresh }: TrainingViewProps) {
  const [selectedRunId, setSelectedRunId] = useState<string>(state.trainingRuns[0]?.id ?? '');
  const [genModelId, setGenModelId] = useState<string>(state.models[0]?.id ?? '');
  const [prompt, setPrompt] = useState('Nexora');
  const [temperature, setTemperature] = useState(0.8);
  const [maxTokens, setMaxTokens] = useState(48);
  const [genResult, setGenResult] = useState<{
    text: string;
    tokensGenerated: number;
    latencyMs: number;
  } | null>(null);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedRun =
    state.trainingRuns.find((r) => r.id === selectedRunId) ?? state.trainingRuns[0] ?? null;
  const activeGenModelId = genModelId || state.models[0]?.id || '';

  const handleStop = async (runId: string) => {
    await fetch(`/api/training/${runId}/stop`, { method: 'POST' });
    await onRefresh();
  };

  const handleGenerate = async () => {
    if (!activeGenModelId) return;
    setError(null);
    setGenerating(true);
    try {
      const res = await fetch(`/api/models/${activeGenModelId}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, maxTokens, temperature }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not generate text.');
      setGenResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Generation failed.');
    } finally {
      setGenerating(false);
    }
  };

  const handleDeleteModel = async (id: string) => {
    await fetch(`/api/models/${id}`, { method: 'DELETE' });
    await onRefresh();
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Model Training & Live Generation
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Watch live training progress, inspect step-by-step loss, and test text generation from any
          trained checkpoint.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Training Run Chart & Selector */}
        <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Training Run Monitor
              </h2>
              <p className="text-xs text-[#A7B0BB]">
                {selectedRun
                  ? `${selectedRun.modelName} · ${selectedRun.status} · Step ${selectedRun.currentStep}/${selectedRun.totalSteps}`
                  : 'No runs recorded yet'}
              </p>
            </div>
            <div className="flex items-center gap-2">
              {state.trainingRuns.length > 0 && (
                <select
                  value={selectedRun?.id ?? ''}
                  onChange={(e) => setSelectedRunId(e.target.value)}
                  className="rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-1.5 text-xs text-[#F1F5F9]"
                >
                  {state.trainingRuns.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.modelName} ({r.status})
                    </option>
                  ))}
                </select>
              )}
              {selectedRun?.status === 'running' && (
                <button
                  type="button"
                  onClick={() => handleStop(selectedRun.id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-red-500/40 bg-red-500/10 px-2.5 py-1.5 text-xs text-red-300"
                >
                  <Square className="h-3 w-3" />
                  Stop
                </button>
              )}
            </div>
          </div>

          <LossCurveChart metrics={selectedRun?.metrics ?? []} height={240} />

          {selectedRun && selectedRun.metrics.length > 0 && (
            <div className="grid grid-cols-3 gap-3 pt-1 font-mono text-xs tabular-nums">
              <div className="rounded-lg bg-[#080B0F] p-3">
                <div className="text-[#A7B0BB]">Latest Train Loss</div>
                <div className="mt-1 text-base font-semibold text-[#16C784]">
                  {selectedRun.metrics[selectedRun.metrics.length - 1].trainLoss.toFixed(4)}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B0F] p-3">
                <div className="text-[#A7B0BB]">Round Progress</div>
                <div className="mt-1 text-base font-semibold text-[#F1F5F9]">
                  {selectedRun.currentEpoch} / {selectedRun.totalEpochs}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B0F] p-3">
                <div className="text-[#A7B0BB]">Throughput</div>
                <div className="mt-1 text-base font-semibold text-[#268BFF]">
                  {selectedRun.metrics[selectedRun.metrics.length - 1].tokensPerSec} tok/s
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Live Text Generation Tester */}
        <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5">
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Live Model Generation
          </h2>

          {state.models.length === 0 ? (
            <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-6 text-sm text-[#A7B0BB]">
              Train a model in the Model Creation Studio first to generate text here.
            </div>
          ) : (
            <>
              <div>
                <label className="mb-1 block text-xs text-[#A7B0BB]">Choose Checkpoint</label>
                <select
                  value={activeGenModelId}
                  onChange={(e) => setGenModelId(e.target.value)}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
                >
                  {state.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.kind})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs text-[#A7B0BB]">Starting Prompt</label>
                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-sm text-[#F1F5F9] focus:border-[#16C784] focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                    <span>Creativity</span>
                    <span className="font-mono tabular-nums text-[#F1F5F9]">{temperature}</span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={1.5}
                    step={0.1}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="w-full accent-[#16C784]"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                    <span>Max Pieces</span>
                    <span className="font-mono tabular-nums text-[#F1F5F9]">{maxTokens}</span>
                  </div>
                  <input
                    type="range"
                    min={12}
                    max={120}
                    step={4}
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(Number(e.target.value))}
                    className="w-full accent-[#268BFF]"
                  />
                </div>
              </div>

              {error && (
                <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                  {error}
                </div>
              )}

              <button
                type="button"
                disabled={generating}
                onClick={handleGenerate}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
              >
                <Sparkles className="h-4 w-4" />
                {generating ? 'Generating...' : 'Generate Text'}
              </button>

              {genResult && (
                <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-3.5">
                  <div className="mb-1.5 flex items-center justify-between text-xs text-[#A7B0BB]">
                    <span>Generated Output</span>
                    <span className="font-mono tabular-nums text-[#16C784]">
                      {genResult.tokensGenerated} tokens · {genResult.latencyMs.toFixed(1)} ms
                    </span>
                  </div>
                  <p className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-[#F1F5F9]">
                    {genResult.text}
                  </p>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* Saved Models List */}
      <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
        <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
          Saved Model Checkpoints
        </h2>
        {state.models.length === 0 ? (
          <p className="text-sm text-[#A7B0BB]">No checkpoints saved yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-[#26343C] text-xs text-[#A7B0BB]">
                  <th className="pb-2.5 font-medium">Name</th>
                  <th className="pb-2.5 font-medium">Dataset</th>
                  <th className="pb-2.5 text-right font-medium">Parameters</th>
                  <th className="pb-2.5 text-right font-medium">Size</th>
                  <th className="pb-2.5 text-right font-medium">Final Loss</th>
                  <th className="pb-2.5 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#26343C]/60">
                {state.models.map((m) => (
                  <tr key={m.id}>
                    <td className="py-2.5 pr-3 font-medium text-[#F1F5F9]">{m.name}</td>
                    <td className="py-2.5 pr-3 text-xs text-[#A7B0BB]">{m.datasetName}</td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                      {m.config.parameterCount.toLocaleString()}
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#A7B0BB]">
                      {(m.sizeBytes / 1024).toFixed(1)} KB
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#16C784]">
                      {m.finalLoss !== null ? m.finalLoss.toFixed(4) : '—'}
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => handleDeleteModel(m.id)}
                        className="rounded p-1.5 text-[#A7B0BB] hover:bg-[#080B0F] hover:text-red-400"
                        aria-label={`Delete ${m.name}`}
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
