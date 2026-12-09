import { useState, type FormEvent } from 'react';
import { Download } from 'lucide-react';
import { AppStateSnapshot } from '../types';

interface OptimizationViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function OptimizationView({ state, onRefresh }: OptimizationViewProps) {
  const readyModels = state.models.filter((m) => m.status === 'ready');
  const [modelId, setModelId] = useState(readyModels[0]?.id ?? '');
  const [technique, setTechnique] = useState<
    'quantize-8bit' | 'quantize-4bit' | 'prune-magnitude' | 'distill'
  >('quantize-8bit');
  const [sparsityPct, setSparsityPct] = useState(35);
  const [epochs, setEpochs] = useState(6);
  const [newName, setNewName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedModelId = modelId || readyModels[0]?.id || '';

  const handleOptimize = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedModelId) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/optimize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: selectedModelId,
          technique,
          sparsityPct,
          epochs,
          newName: newName.trim() || undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Optimization failed.');
      setNewName('');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Optimization failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Model Optimization & Compression
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Reduce model memory footprint and speed up delivery using weight compression, pruning, or
          compact student training.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleOptimize}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Optimize Saved Model
          </h2>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Source Model</label>
            <select
              value={selectedModelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {readyModels.length === 0 && <option value="">No ready models yet</option>}
              {readyModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({(m.sizeBytes / 1024).toFixed(1)} KB)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs text-[#A7B0BB]">Optimization Method</label>
            <div className="grid grid-cols-2 gap-2">
              {[
                { id: 'quantize-8bit' as const, label: '8-Bit Compression' },
                { id: 'quantize-4bit' as const, label: '4-Bit Compression' },
                { id: 'prune-magnitude' as const, label: 'Weight Pruning' },
                { id: 'distill' as const, label: 'Compact Student' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setTechnique(opt.id)}
                  className={`rounded-lg border px-3 py-2 text-xs font-medium ${
                    technique === opt.id
                      ? 'border-[#16C784] bg-[#16C784]/15 text-[#16C784]'
                      : 'border-[#26343C] bg-[#080B0F] text-[#A7B0BB]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {technique === 'prune-magnitude' && (
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Weights to Zero Out (Sparsity)</span>
                <span className="font-mono text-[#F1F5F9]">{sparsityPct}%</span>
              </div>
              <input
                type="range"
                min={10}
                max={75}
                step={5}
                value={sparsityPct}
                onChange={(e) => setSparsityPct(Number(e.target.value))}
                className="w-full accent-[#16C784]"
              />
            </div>
          )}

          {technique === 'distill' && (
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Student Training Rounds</span>
                <span className="font-mono text-[#F1F5F9]">{epochs}</span>
              </div>
              <input
                type="range"
                min={2}
                max={15}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full accent-[#268BFF]"
              />
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">
              Output Model Name (optional)
            </label>
            <input
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Auto-named if left blank"
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            />
          </div>

          <button
            type="submit"
            disabled={busy || readyModels.length === 0}
            className="w-full rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
          >
            {busy ? 'Applying Optimization...' : 'Run Optimization'}
          </button>
        </form>

        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Optimization History & Exports
          </h2>
          {state.optimizations.length === 0 ? (
            <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-8 text-center text-sm text-[#A7B0BB]">
              Run compression, pruning, or distillation on a trained checkpoint to compare file
              size, sparsity, and perplexity.
            </div>
          ) : (
            <div className="space-y-3">
              {state.optimizations.map((opt) => (
                <div
                  key={opt.id}
                  className="rounded-lg border border-[#26343C] bg-[#080B0F] p-4 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-semibold text-[#F1F5F9]">{opt.optimizedModelName}</span>
                      <span className="ml-2 text-[#A7B0BB]">
                        from {opt.sourceModelName} · {opt.technique}
                      </span>
                    </div>
                    <a
                      href={`/api/models/${opt.optimizedModelId}/export`}
                      download
                      className="inline-flex items-center gap-1 text-[#16C784] hover:underline"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Export JSON
                    </a>
                  </div>
                  <div className="mt-3 grid grid-cols-2 gap-3 font-mono tabular-nums sm:grid-cols-4">
                    <div>
                      <div className="text-[#A7B0BB]">Size Change</div>
                      <div className="text-[#16C784]">{opt.sizeReductionPct}%</div>
                    </div>
                    <div>
                      <div className="text-[#A7B0BB]">Sparsity</div>
                      <div className="text-[#F1F5F9]">{opt.sparsityPct}%</div>
                    </div>
                    <div>
                      <div className="text-[#A7B0BB]">Perplexity</div>
                      <div className="text-[#F1F5F9]">
                        {opt.originalPerplexity} → {opt.optimizedPerplexity}
                      </div>
                    </div>
                    <div>
                      <div className="text-[#A7B0BB]">Est. Speedup</div>
                      <div className="text-[#268BFF]">{opt.speedupFactor}x</div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
