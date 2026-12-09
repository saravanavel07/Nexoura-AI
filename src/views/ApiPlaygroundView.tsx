import { useState, type FormEvent } from 'react';
import { Send } from 'lucide-react';
import { AppStateSnapshot } from '../types';

interface ApiPlaygroundViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

export function ApiPlaygroundView({ state, onRefresh }: ApiPlaygroundViewProps) {
  const activeDeployments = state.deployments.filter((d) => d.status === 'active');
  const [selectedDepId, setSelectedDepId] = useState(activeDeployments[0]?.id ?? '');
  const [prompt, setPrompt] = useState('Nexora Studio');
  const [maxTokens, setMaxTokens] = useState(40);
  const [temperature, setTemperature] = useState(0.8);
  const [responseJson, setResponseJson] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const depId = selectedDepId || activeDeployments[0]?.id || '';
  const activeDep = activeDeployments.find((d) => d.id === depId) ?? null;

  const handleSend = async (e: FormEvent) => {
    e.preventDefault();
    if (!activeDep) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch(activeDep.endpointPath, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          max_tokens: maxTokens,
          temperature,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Request failed.');
      setResponseJson(JSON.stringify(data, null, 2));
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Request failed.');
    } finally {
      setBusy(false);
    }
  };

  const sampleCurl = activeDep
    ? `curl -X POST "${window.location.origin}${activeDep.endpointPath}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"prompt": ${JSON.stringify(prompt)}, "max_tokens": ${maxTokens}, "temperature": ${temperature}}'`
    : 'Deploy a model first in Model Deployment to generate an API endpoint.';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          API Playground
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Send live HTTP requests to any published local model endpoint and inspect the JSON
          response.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleSend}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Published Endpoint</label>
            <select
              value={depId}
              onChange={(e) => setSelectedDepId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {activeDeployments.length === 0 && (
                <option value="">No active endpoints deployed yet</option>
              )}
              {activeDeployments.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.modelName} ({d.endpointPath})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Prompt Text</label>
            <textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-sm text-[#F1F5F9]"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Max Pieces</span>
                <span className="font-mono text-[#F1F5F9]">{maxTokens}</span>
              </div>
              <input
                type="range"
                min={8}
                max={120}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full accent-[#16C784]"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs text-[#A7B0BB]">
                <span>Creativity</span>
                <span className="font-mono text-[#F1F5F9]">{temperature}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={1.5}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[#268BFF]"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={busy || !activeDep}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {busy ? 'Sending Request...' : 'Send Live Request'}
          </button>
        </form>

        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="mb-2 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Live JSON Response
            </h2>
            <pre className="min-h-[180px] overflow-auto rounded-lg border border-[#26343C] bg-[#080B0F] p-4 font-mono text-xs text-[#16C784]">
              {responseJson ?? 'Send a request on the left to inspect the real API output.'}
            </pre>
          </div>

          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="mb-2 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              cURL Request Snippet
            </h2>
            <pre className="overflow-auto rounded-lg border border-[#26343C] bg-[#080B0F] p-4 font-mono text-xs text-[#A7B0BB]">
              {sampleCurl}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
