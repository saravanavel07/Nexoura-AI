import { useState, type FormEvent } from 'react';
import { Rocket, Pause, Play, Trash2, Download } from 'lucide-react';
import { AppStateSnapshot } from '../types';

interface DeploymentViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function DeploymentView({ state, onRefresh }: DeploymentViewProps) {
  const readyModels = state.models.filter((m) => m.status === 'ready');
  const [modelId, setModelId] = useState(readyModels[0]?.id ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedModelId = modelId || readyModels[0]?.id || '';

  const handleDeploy = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedModelId) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/deployments', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: selectedModelId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Deployment failed.');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deployment failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleToggleStatus = async (id: string, current: 'active' | 'paused') => {
    await fetch(`/api/deployments/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: current === 'active' ? 'paused' : 'active' }),
    });
    await onRefresh();
  };

  const handleRemove = async (id: string) => {
    await fetch(`/api/deployments/${id}`, { method: 'DELETE' });
    await onRefresh();
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Model Deployment Studio
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Publish trained checkpoints as local HTTP API endpoints, monitor request volume, or
          download model bundles.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <form
        onSubmit={handleDeploy}
        className="flex flex-wrap items-end gap-4 rounded-xl border border-[#26343C] bg-[#111820] p-5"
      >
        <div className="min-w-[240px] flex-1">
          <label className="mb-1.5 block text-xs text-[#A7B0BB]">Choose Ready Model</label>
          <select
            value={selectedModelId}
            onChange={(e) => setModelId(e.target.value)}
            className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
          >
            {readyModels.length === 0 && <option value="">Train a model first</option>}
            {readyModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.kind})
              </option>
            ))}
          </select>
        </div>
        <button
          type="submit"
          disabled={busy || readyModels.length === 0}
          className="inline-flex items-center gap-2 rounded-lg bg-[#16C784] px-5 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
        >
          <Rocket className="h-4 w-4" />
          {busy ? 'Publishing...' : 'Publish Endpoint'}
        </button>
      </form>

      <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
        <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
          Active & Paused Endpoints
        </h2>
        {state.deployments.length === 0 ? (
          <p className="text-sm text-[#A7B0BB]">No endpoints published yet.</p>
        ) : (
          <div className="space-y-3">
            {state.deployments.map((dep) => (
              <div
                key={dep.id}
                className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-[#26343C] bg-[#080B0F] p-4"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-3">
                    <span className="font-semibold text-[#F1F5F9]">{dep.modelName}</span>
                    <span
                      className={`text-xs font-medium ${
                        dep.status === 'active' ? 'text-[#16C784]' : 'text-[#A7B0BB]'
                      }`}
                    >
                      {dep.status}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-xs text-[#268BFF]">
                    POST {dep.endpointPath}
                  </div>
                  <div className="mt-1 text-xs text-[#A7B0BB] tabular-nums">
                    {dep.requestCount} requests · Avg latency {dep.avgLatencyMs} ms
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <a
                    href={`/api/models/${dep.modelId}/export`}
                    download
                    className="inline-flex items-center gap-1 rounded-lg border border-[#26343C] bg-[#111820] px-2.5 py-1.5 text-xs text-[#F1F5F9] hover:border-[#16C784]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Export
                  </a>
                  <button
                    type="button"
                    onClick={() => handleToggleStatus(dep.id, dep.status)}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#26343C] bg-[#111820] px-2.5 py-1.5 text-xs text-[#F1F5F9] hover:border-[#268BFF]"
                  >
                    {dep.status === 'active' ? (
                      <>
                        <Pause className="h-3.5 w-3.5" /> Pause
                      </>
                    ) : (
                      <>
                        <Play className="h-3.5 w-3.5" /> Resume
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleRemove(dep.id)}
                    className="rounded-lg border border-[#26343C] bg-[#111820] p-1.5 text-[#A7B0BB] hover:text-red-400"
                    aria-label={`Remove ${dep.modelName} endpoint`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
