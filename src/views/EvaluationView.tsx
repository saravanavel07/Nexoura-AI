import { useState, type FormEvent } from 'react';
import { AppStateSnapshot } from '../types';
import { BarMetricChart } from '../components/Charts';

interface EvaluationViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function EvaluationView({ state, onRefresh }: EvaluationViewProps) {
  const readyModels = state.models.filter((m) => m.status === 'ready');
  const [modelId, setModelId] = useState(readyModels[0]?.id ?? '');
  const [datasetId, setDatasetId] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedModelId = modelId || readyModels[0]?.id || '';

  const handleEvaluate = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedModelId) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: selectedModelId,
          datasetId: datasetId || undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Evaluation failed.');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Model Evaluation Studio
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Measure validation loss, perplexity, phrase overlap (ROUGE-1 / BLEU-1), and generation
          speed on held-out text.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleEvaluate}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Run Quality & Speed Check
          </h2>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Checkpoint to Check</label>
            <select
              value={selectedModelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {readyModels.length === 0 && <option value="">No trained models ready</option>}
              {readyModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.kind})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Test Dataset</label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              <option value="">Use model&apos;s own validation split</option>
              {state.datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>

          <button
            type="submit"
            disabled={busy || readyModels.length === 0}
            className="w-full rounded-lg bg-[#268BFF] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#3a96ff] disabled:opacity-50"
          >
            {busy ? 'Running Benchmark...' : 'Run Evaluation'}
          </button>
        </form>

        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Perplexity Comparison
          </h2>
          <BarMetricChart
            items={state.evaluations.slice(0, 6).map((e) => ({
              label: `${e.modelName} (${e.datasetName})`,
              value: e.perplexity,
              unit: 'ppl',
            }))}
            primaryLabel="Validation Perplexity"
            emptyText="Run an evaluation on the left to record validation metrics."
          />
        </div>
      </div>

      {/* Results History */}
      <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
        <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
          Evaluation Reports
        </h2>
        {state.evaluations.length === 0 ? (
          <p className="text-sm text-[#A7B0BB]">No evaluations recorded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-[#26343C] text-xs text-[#A7B0BB]">
                  <th className="pb-2.5 font-medium">Model</th>
                  <th className="pb-2.5 font-medium">Dataset</th>
                  <th className="pb-2.5 text-right font-medium">Val Loss</th>
                  <th className="pb-2.5 text-right font-medium">Perplexity</th>
                  <th className="pb-2.5 text-right font-medium">ROUGE-1</th>
                  <th className="pb-2.5 text-right font-medium">BLEU-1</th>
                  <th className="pb-2.5 text-right font-medium">Latency</th>
                  <th className="pb-2.5 text-right font-medium">Speed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#26343C]/60">
                {state.evaluations.map((ev) => (
                  <tr key={ev.id}>
                    <td className="py-2.5 pr-3 font-medium text-[#F1F5F9]">{ev.modelName}</td>
                    <td className="py-2.5 pr-3 text-xs text-[#A7B0BB]">{ev.datasetName}</td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                      {ev.valLoss.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#16C784]">
                      {ev.perplexity}
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                      {ev.rouge1Score}
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                      {ev.bleu1Score}
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#A7B0BB]">
                      {ev.avgLatencyMs} ms/tok
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#268BFF]">
                      {ev.tokensPerSec} tok/s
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
