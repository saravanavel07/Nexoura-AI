import { useState, type ChangeEvent, type FormEvent } from 'react';
import { Trash2, Upload, Eye } from 'lucide-react';
import { DatasetRecord } from '../types';

interface DatasetsViewProps {
  datasets: DatasetRecord[];
  onRefresh: () => Promise<void>;
}

export function DatasetsView({ datasets, onRefresh }: DatasetsViewProps) {
  const [name, setName] = useState('');
  const [filename, setFilename] = useState('');
  const [content, setContent] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previewDataset, setPreviewDataset] = useState<{ name: string; content: string } | null>(null);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    const text = await file.text();
    setFilename(file.name);
    if (!name.trim()) {
      setName(file.name.replace(/\.[^/.]+$/, ''));
    }
    setContent(text);
  };

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (content.trim().length < 10) {
      setError('Please upload a file or paste at least 10 characters of text.');
      return;
    }
    setSaving(true);
    try {
      const res = await fetch('/api/datasets', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: name.trim() || 'Custom Text Dataset',
          filename: filename || undefined,
          content,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not save dataset.');
      setName('');
      setFilename('');
      setContent('');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save dataset.');
    } finally {
      setSaving(false);
    }
  };

  const handleLoadStarter = async (key: 'handbook' | 'support') => {
    setError(null);
    setSaving(true);
    try {
      const res = await fetch('/api/datasets/starter', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to load sample dataset.');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load sample dataset.');
    } finally {
      setSaving(false);
    }
  };

  const handlePreview = async (id: string) => {
    const res = await fetch(`/api/datasets/${id}/content`);
    if (res.ok) {
      const data = await res.json();
      setPreviewDataset({ name: data.name, content: data.content });
    }
  };

  const handleDelete = async (id: string) => {
    await fetch(`/api/datasets/${id}`, { method: 'DELETE' });
    await onRefresh();
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
            Dataset Management
          </h1>
          <p className="mt-1 text-sm text-[#A7B0BB]">
            Upload TXT, CSV, or JSON text files or paste your own examples to train models.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={saving}
            onClick={() => handleLoadStarter('handbook')}
            className="whitespace-nowrap rounded-lg border border-[#26343C] bg-[#111820] px-3.5 py-2 text-xs font-medium text-[#F1F5F9] hover:border-[#16C784]"
          >
            Load Sample Handbook
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={() => handleLoadStarter('support')}
            className="whitespace-nowrap rounded-lg border border-[#26343C] bg-[#111820] px-3.5 py-2 text-xs font-medium text-[#F1F5F9] hover:border-[#268BFF]"
          >
            Load Support CSV Sample
          </button>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Upload / Paste Form */}
        <form
          onSubmit={handleCreate}
          className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5"
        >
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Add New Dataset
          </h2>

          {error && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">Dataset Name</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Company Help Articles"
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9] placeholder-[#A7B0BB]/50 focus:border-[#16C784] focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
              Upload File (.txt, .csv, .json)
            </label>
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-[#26343C] bg-[#080B0F] px-4 py-3 text-xs text-[#A7B0BB] transition-colors hover:border-[#268BFF] hover:text-[#F1F5F9]">
              <Upload className="h-4 w-4 text-[#268BFF]" />
              <span>{filename || 'Choose a file from your computer'}</span>
              <input
                type="file"
                accept=".txt,.csv,.json,.md"
                onChange={handleFileChange}
                className="hidden"
              />
            </label>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
              Or Paste Training Text Directly
            </label>
            <textarea
              rows={7}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste sentences, Q&A pairs, notes, or CSV rows here..."
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs text-[#F1F5F9] placeholder-[#A7B0BB]/50 focus:border-[#16C784] focus:outline-none"
            />
          </div>

          <button
            type="submit"
            disabled={saving}
            className="w-full rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] transition-colors hover:bg-[#19dc92] disabled:opacity-50"
          >
            {saving ? 'Saving Dataset...' : 'Save Dataset'}
          </button>
        </form>

        {/* Dataset Inventory */}
        <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <div className="flex items-center justify-between">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Saved Datasets
            </h2>
            <span className="font-mono text-xs tabular-nums text-[#A7B0BB]">
              {datasets.length} total
            </span>
          </div>

          {datasets.length === 0 ? (
            <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-8 text-center text-sm text-[#A7B0BB]">
              No datasets saved yet. Upload a text file on the left or click Load Sample Handbook
              above to get started.
            </div>
          ) : (
            <div className="space-y-3">
              {datasets.map((ds) => (
                <div
                  key={ds.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#26343C] bg-[#080B0F] p-4"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium text-[#F1F5F9]">{ds.name}</div>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[#A7B0BB] tabular-nums">
                      <span>{ds.filename}</span>
                      <span>·</span>
                      <span>{ds.format.toUpperCase()}</span>
                      <span>·</span>
                      <span>{ds.wordCount.toLocaleString()} words</span>
                      <span>·</span>
                      <span>{ds.lineCount.toLocaleString()} lines</span>
                      <span>·</span>
                      <span>{(ds.sizeBytes / 1024).toFixed(1)} KB</span>
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handlePreview(ds.id)}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#26343C] bg-[#111820] px-2.5 py-1.5 text-xs text-[#F1F5F9] hover:border-[#268BFF]"
                    >
                      <Eye className="h-3.5 w-3.5" />
                      View
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(ds.id)}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#26343C] bg-[#111820] px-2.5 py-1.5 text-xs text-[#A7B0BB] hover:border-red-500/50 hover:text-red-400"
                      aria-label={`Delete ${ds.name}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {previewDataset && (
            <div className="mt-4 rounded-lg border border-[#26343C] bg-[#080B0F] p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-medium text-[#16C784]">
                  Preview: {previewDataset.name}
                </span>
                <button
                  type="button"
                  onClick={() => setPreviewDataset(null)}
                  className="text-xs text-[#A7B0BB] hover:text-[#F1F5F9]"
                >
                  Close
                </button>
              </div>
              <pre className="max-h-56 overflow-auto whitespace-pre-wrap font-mono text-xs text-[#A7B0BB]">
                {previewDataset.content}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
