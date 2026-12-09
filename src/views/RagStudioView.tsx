import { useState, type ChangeEvent, type FormEvent } from 'react';
import { Upload, Search, CheckCircle2 } from 'lucide-react';
import { RagCollectionRecord } from '../types';

interface RagStudioViewProps {
  collections: RagCollectionRecord[];
  onRefresh: () => Promise<void>;
}

interface SearchHit {
  chunkId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  score: number;
}

export function RagStudioView({ collections, onRefresh }: RagStudioViewProps) {
  const [colName, setColName] = useState('Knowledge Base');
  const [chunkSize, setChunkSize] = useState(420);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [activeColId, setActiveColId] = useState<string>(collections[0]?.id ?? '');

  const [pastedDocName, setPastedDocName] = useState('notes.txt');
  const [pastedDocText, setPastedDocText] = useState('');
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(4);
  const [answer, setAnswer] = useState<string | null>(null);
  const [sources, setSources] = useState<SearchHit[]>([]);

  // Retrieval Accuracy Evaluation
  const [evalCasesText, setEvalCasesText] = useState(
    'How does document search cite sources? | source\nWhat files can be uploaded? | PDF'
  );
  const [evalResult, setEvalResult] = useState<{
    hitRate: number;
    mrr: number;
    results: Array<{ query: string; expectedTerm: string; hit: boolean; rank: number | null; topScore: number }>;
  } | null>(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedColId = activeColId || collections[0]?.id || '';
  const selectedCol = collections.find((c) => c.id === selectedColId) ?? null;

  const handleCreateCollection = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const res = await fetch('/api/rag/collections', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: colName, chunkSize, chunkOverlap }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not create collection.');
      await onRefresh();
      setActiveColId(data.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Creation failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !selectedColId) return;
    setError(null);
    setBusy(true);
    try {
      const arrayBuf = await file.arrayBuffer();
      const bytes = new Uint8Array(arrayBuf);
      let binary = '';
      for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
      const base64Content = btoa(binary);

      const res = await fetch(`/api/rag/collections/${selectedColId}/documents`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, base64Content }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Document indexing failed.');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleAddPastedDoc = async () => {
    if (!selectedColId || !pastedDocText.trim()) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch(`/api/rag/collections/${selectedColId}/documents`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: pastedDocName || 'notes.txt',
          plainText: pastedDocText,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Indexing failed.');
      setPastedDocText('');
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Indexing failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedColId || !query.trim()) return;
    setError(null);
    setBusy(true);
    try {
      const res = await fetch(`/api/rag/collections/${selectedColId}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, topK }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Query failed.');
      setAnswer(data.answer);
      setSources(data.sources);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleEvaluateRetrieval = async () => {
    if (!selectedColId) return;
    setError(null);
    const cases = evalCasesText
      .split('\n')
      .map((line) => line.split('|'))
      .filter((parts) => parts.length === 2 && parts[0].trim() && parts[1].trim())
      .map(([q, expectedTerm]) => ({ query: q.trim(), expectedTerm: expectedTerm.trim() }));

    if (cases.length === 0) {
      setError('Enter at least one line formatted as: Question | Expected Word');
      return;
    }

    setBusy(true);
    try {
      const res = await fetch(`/api/rag/collections/${selectedColId}/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cases, topK: 3 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Evaluation failed.');
      setEvalResult(data);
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
          RAG Development Studio (Document Q&A)
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Upload PDF, TXT, or CSV documents, index searchable passages, ask questions, and verify
          every answer with exact source citations.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Collection Setup & Document Upload */}
        <div className="space-y-5 lg:col-span-5">
          <form
            onSubmit={handleCreateCollection}
            className="space-y-3 rounded-xl border border-[#26343C] bg-[#111820] p-5"
          >
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              1. Create Document Collection
            </h2>
            <input
              type="text"
              value={colName}
              onChange={(e) => setColName(e.target.value)}
              placeholder="Collection name"
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            />
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <div className="mb-1 flex justify-between text-[#A7B0BB]">
                  <span>Passage Size</span>
                  <span className="font-mono text-[#F1F5F9]">{chunkSize} chars</span>
                </div>
                <input
                  type="range"
                  min={150}
                  max={1000}
                  step={30}
                  value={chunkSize}
                  onChange={(e) => setChunkSize(Number(e.target.value))}
                  className="w-full accent-[#16C784]"
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between text-[#A7B0BB]">
                  <span>Overlap</span>
                  <span className="font-mono text-[#F1F5F9]">{chunkOverlap} chars</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={250}
                  step={10}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value))}
                  className="w-full accent-[#268BFF]"
                />
              </div>
            </div>
            <button
              type="submit"
              disabled={busy}
              className="w-full rounded-lg bg-[#268BFF] px-4 py-2 text-xs font-semibold text-white hover:bg-[#3a96ff]"
            >
              Create Collection
            </button>
          </form>

          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              2. Upload Documents
            </h2>
            <select
              value={selectedColId}
              onChange={(e) => setActiveColId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {collections.length === 0 && <option value="">Create a collection first</option>}
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.documentCount} files · {c.chunkCount} passages)
                </option>
              ))}
            </select>

            {selectedCol && (
              <>
                <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-[#26343C] bg-[#080B0F] px-4 py-3 text-xs text-[#A7B0BB] hover:border-[#16C784] hover:text-[#F1F5F9]">
                  <Upload className="h-4 w-4 text-[#16C784]" />
                  <span>Upload PDF, TXT, or CSV file</span>
                  <input
                    type="file"
                    accept=".pdf,.txt,.csv,.md"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                </label>

                <div className="space-y-2 border-t border-[#26343C] pt-3">
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={pastedDocName}
                      onChange={(e) => setPastedDocName(e.target.value)}
                      placeholder="Document title"
                      className="w-40 rounded-lg border border-[#26343C] bg-[#080B0F] px-2.5 py-1.5 text-xs text-[#F1F5F9]"
                    />
                    <button
                      type="button"
                      disabled={busy || !pastedDocText.trim()}
                      onClick={handleAddPastedDoc}
                      className="flex-1 rounded-lg bg-[#16C784] px-3 py-1.5 text-xs font-semibold text-[#080B0F] disabled:opacity-50"
                    >
                      Index Pasted Text
                    </button>
                  </div>
                  <textarea
                    rows={4}
                    value={pastedDocText}
                    onChange={(e) => setPastedDocText(e.target.value)}
                    placeholder="Or paste document text here to index into searchable passages..."
                    className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-2.5 text-xs text-[#F1F5F9]"
                  />
                </div>

                {selectedCol.documents.length > 0 && (
                  <div className="space-y-1.5 border-t border-[#26343C] pt-3">
                    <div className="text-xs font-medium text-[#A7B0BB]">Indexed Files</div>
                    {selectedCol.documents.map((doc) => (
                      <div
                        key={doc.id}
                        className="flex items-center justify-between text-xs text-[#F1F5F9]"
                      >
                        <span className="truncate pr-2">{doc.filename}</span>
                        <span className="shrink-0 font-mono tabular-nums text-[#A7B0BB]">
                          {doc.chunkCount} passages
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* Right: Ask Questions + Evaluate Retrieval */}
        <div className="space-y-6 lg:col-span-7">
          <form
            onSubmit={handleSearch}
            className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5"
          >
            <div className="flex items-center justify-between">
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                3. Ask Questions & Inspect Sources
              </h2>
              <div className="flex items-center gap-2 text-xs text-[#A7B0BB]">
                <span>Passages:</span>
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="rounded border border-[#26343C] bg-[#080B0F] px-2 py-1 text-xs text-[#F1F5F9]"
                >
                  <option value={2}>Top 2</option>
                  <option value={4}>Top 4</option>
                  <option value={6}>Top 6</option>
                </select>
              </div>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question about your uploaded files..."
                className="min-w-0 flex-1 rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2.5 text-sm text-[#F1F5F9]"
              />
              <button
                type="submit"
                disabled={busy || !selectedColId}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] disabled:opacity-50"
              >
                <Search className="h-4 w-4" />
                Search
              </button>
            </div>

            {answer !== null && (
              <div className="space-y-4 pt-2">
                <div className="rounded-lg border border-[#16C784]/40 bg-[#080B0F] p-4">
                  <div className="mb-1.5 text-xs font-medium text-[#16C784]">
                    Grounded Answer from Indexed Passages
                  </div>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-[#F1F5F9]">
                    {answer}
                  </p>
                </div>

                {sources.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-[#A7B0BB]">Matched Source Passages</div>
                    {sources.map((s) => (
                      <div
                        key={s.chunkId}
                        className="rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-xs"
                      >
                        <div className="mb-1 flex items-center justify-between text-[#A7B0BB]">
                          <span className="font-medium text-[#268BFF]">
                            {s.filename} · Passage #{s.chunkIndex}
                          </span>
                          <span className="font-mono tabular-nums text-[#16C784]">
                            Match {(s.score * 100).toFixed(1)}%
                          </span>
                        </div>
                        <p className="text-[#F1F5F9]">{s.text}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </form>

          {/* Retrieval Accuracy Evaluator */}
          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              4. Check Search Accuracy
            </h2>
            <p className="text-xs text-[#A7B0BB]">
              Enter one test check per line as <span className="font-mono text-[#F1F5F9]">Question | Expected Keyword</span>.
            </p>
            <textarea
              rows={3}
              value={evalCasesText}
              onChange={(e) => setEvalCasesText(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs text-[#F1F5F9]"
            />
            <button
              type="button"
              disabled={busy || !selectedColId}
              onClick={handleEvaluateRetrieval}
              className="rounded-lg border border-[#26343C] bg-[#080B0F] px-4 py-2 text-xs font-semibold text-[#F1F5F9] hover:border-[#268BFF] disabled:opacity-50"
            >
              Measure Retrieval Accuracy
            </button>

            {evalResult && (
              <div className="space-y-3 rounded-lg border border-[#26343C] bg-[#080B0F] p-4">
                <div className="flex gap-6 font-mono text-xs tabular-nums">
                  <div>
                    <span className="text-[#A7B0BB]">Hit Rate@3: </span>
                    <span className="font-semibold text-[#16C784]">
                      {(evalResult.hitRate * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-[#A7B0BB]">MRR Score: </span>
                    <span className="font-semibold text-[#268BFF]">
                      {evalResult.mrr.toFixed(2)}
                    </span>
                  </div>
                </div>
                <div className="space-y-1.5 text-xs">
                  {evalResult.results.map((r, i) => (
                    <div key={i} className="flex items-center justify-between gap-2">
                      <span className="truncate text-[#F1F5F9]">{r.query}</span>
                      <span className={`shrink-0 font-mono ${r.hit ? 'text-[#16C784]' : 'text-red-400'}`}>
                        {r.hit ? (
                          <span className="inline-flex items-center gap-1">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Rank #{r.rank}
                          </span>
                        ) : (
                          'Missed'
                        )}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
