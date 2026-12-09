import { useState, type FormEvent } from 'react';
import { ShieldCheck, Trash2 } from 'lucide-react';
import { StoredCredentialSafe, SystemStatus } from '../types';

interface SettingsViewProps {
  credentials: StoredCredentialSafe[];
  systemStatus: SystemStatus | null;
  onRefresh: () => Promise<void>;
}

export function SettingsView({ credentials, systemStatus, onRefresh }: SettingsViewProps) {
  const [provider, setProvider] = useState('Hugging Face');
  const [label, setLabel] = useState('');
  const [secretValue, setSecretValue] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSavedNotice(null);
    if (!label.trim() || !secretValue.trim()) {
      setError('Enter both a label and a credential token.');
      return;
    }
    setBusy(true);
    try {
      const res = await fetch('/api/credentials', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, label, secretValue }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not store credential.');
      setLabel('');
      setSecretValue('');
      setSavedNotice(`Saved masked credential for ${data.provider}.`);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save credential.');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    await fetch(`/api/credentials/${id}`, { method: 'DELETE' });
    await onRefresh();
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Settings & Credential Vault
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Manage optional integration credentials securely on the server. Core studio features work
          100% locally without third-party API keys.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Add Masked Credential */}
        <form
          onSubmit={handleSave}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-[#16C784]" />
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Add Optional Credential
            </h2>
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}
          {savedNotice && (
            <div className="rounded-lg border border-[#16C784]/40 bg-[#16C784]/10 px-3 py-2 text-xs text-[#16C784]">
              {savedNotice}
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Provider</label>
            <select
              value={provider}
              onChange={(e) => setProvider(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              <option value="Hugging Face">Hugging Face</option>
              <option value="Custom Endpoint">Custom Local / Private Endpoint</option>
              <option value="External API">Other External Provider</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Credential Label</label>
            <input
              type="text"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              placeholder="e.g. Read-only Hub Token"
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#A7B0BB]">Secret Value (Masked)</label>
            <input
              type="password"
              autoComplete="off"
              value={secretValue}
              onChange={(e) => setSecretValue(e.target.value)}
              placeholder="Enter key or token..."
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 font-mono text-sm text-[#F1F5F9]"
            />
            <p className="mt-1 text-[11px] text-[#A7B0BB]">
              Stored only in local server storage and never echoed back to browser logs or API
              responses.
            </p>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
          >
            {busy ? 'Validating & Saving...' : 'Save Credential'}
          </button>
        </form>

        {/* Stored Credentials + Environment Info */}
        <div className="space-y-6 lg:col-span-7">
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Stored Credentials ({credentials.length})
            </h2>
            {credentials.length === 0 ? (
              <p className="text-sm text-[#A7B0BB]">
                No external credentials stored. All core Nexora tools run locally without external
                keys.
              </p>
            ) : (
              <div className="space-y-2.5">
                {credentials.map((c) => (
                  <div
                    key={c.id}
                    className="flex items-center justify-between gap-3 rounded-lg border border-[#26343C] bg-[#080B0F] px-4 py-3 text-xs"
                  >
                    <div>
                      <div className="font-medium text-[#F1F5F9]">
                        {c.label} <span className="text-[#A7B0BB]">· {c.provider}</span>
                      </div>
                      <div className="mt-0.5 font-mono text-[#16C784]">{c.maskedValue}</div>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDelete(c.id)}
                      className="rounded p-1.5 text-[#A7B0BB] hover:bg-[#111820] hover:text-red-400"
                      aria-label={`Remove ${c.label}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="mb-3 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Environment & Hardware Profile
            </h2>
            <div className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-[#A7B0BB]">Operating System</span>
                <span className="font-mono text-[#F1F5F9]">{systemStatus?.platform ?? '—'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#A7B0BB]">Runtime</span>
                <span className="font-mono text-[#F1F5F9]">{systemStatus?.nodeVersion ?? '—'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#A7B0BB]">Execution Mode</span>
                <span className="font-mono text-[#16C784]">
                  {systemStatus?.accelerator ?? 'CPU Local'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#A7B0BB]">External Calls</span>
                <span className="font-mono text-[#F1F5F9]">Disabled unless explicitly invoked</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
