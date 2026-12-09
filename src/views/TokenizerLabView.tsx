import { useState } from 'react';
import { DatasetRecord } from '../types';

interface TokenizerLabViewProps {
  datasets: DatasetRecord[];
}

interface AnalysisResult {
  mode: string;
  vocabSize: number;
  mergesCount: number;
  mergesSample: string[];
  vocabSample: string[];
  sampleText: string;
  pieces: Array<{ id: number; piece: string }>;
  decoded: string;
  compressionRatio: number;
}

export function TokenizerLabView({ datasets }: TokenizerLabViewProps) {
  const [datasetId, setDatasetId] = useState<string>(datasets[0]?.id ?? '');
  const [customCorpus, setCustomCorpus] = useState(
    'Nexora builds fast local language models. Clear text splitting helps models learn patterns.'
  );
  const [mode, setMode] = useState<'char' | 'word' | 'bpe'>('bpe');
  const [vocabSize, setVocabSize] = useState(128);
  const [sampleText, setSampleText] = useState('Nexora builds fast local models.');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);

  const runAnalysis = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await fetch('/api/tokenizer/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetId: datasetId || undefined,
          customCorpus: datasetId ? undefined : customCorpus,
          mode,
          vocabSize,
          sampleText,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Analysis failed.');
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Tokenizer analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Tokenizer Laboratory
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          See how plain text is split into numbered pieces before a model reads or writes it.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
              Training Text Source
            </label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9] focus:border-[#16C784] focus:outline-none"
            >
              <option value="">Use custom text below</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.wordCount} words)
                </option>
              ))}
            </select>
          </div>

          {!datasetId && (
            <div>
              <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
                Custom Vocabulary Text
              </label>
              <textarea
                rows={4}
                value={customCorpus}
                onChange={(e) => setCustomCorpus(e.target.value)}
                className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-xs text-[#F1F5F9] focus:border-[#16C784] focus:outline-none"
              />
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
              Splitting Method
            </label>
            <div className="grid grid-cols-3 gap-2">
              {[
                { id: 'bpe' as const, label: 'Subwords (BPE)' },
                { id: 'word' as const, label: 'Whole Words' },
                { id: 'char' as const, label: 'Characters' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setMode(opt.id)}
                  className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                    mode === opt.id
                      ? 'border-[#16C784] bg-[#16C784]/15 text-[#16C784]'
                      : 'border-[#26343C] bg-[#080B0F] text-[#A7B0BB] hover:text-[#F1F5F9]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs text-[#A7B0BB]">
              <span>Vocabulary Size Limit</span>
              <span className="font-mono tabular-nums text-[#F1F5F9]">{vocabSize}</span>
            </div>
            <input
              type="range"
              min={32}
              max={512}
              step={16}
              value={vocabSize}
              onChange={(e) => setVocabSize(Number(e.target.value))}
              className="w-full accent-[#16C784]"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-[#A7B0BB]">
              Test Sentence to Split
            </label>
            <textarea
              rows={3}
              value={sampleText}
              onChange={(e) => setSampleText(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-xs text-[#F1F5F9] focus:border-[#16C784] focus:outline-none"
            />
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <button
            type="button"
            disabled={loading}
            onClick={runAnalysis}
            className="w-full rounded-lg bg-[#16C784] px-4 py-2.5 text-sm font-semibold text-[#080B0F] hover:bg-[#19dc92] disabled:opacity-50"
          >
            {loading ? 'Building Tokenizer...' : 'Split & Inspect Text'}
          </button>
        </div>

        <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            Token Output & Vocabulary
          </h2>

          {!result ? (
            <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-10 text-center text-sm text-[#A7B0BB]">
              Choose a text source and click Split & Inspect Text to view the numbered pieces and
              learned vocabulary.
            </div>
          ) : (
            <div className="space-y-5">
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg bg-[#080B0F] p-3">
                  <div className="text-xs text-[#A7B0BB]">Total Vocabulary</div>
                  <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#F1F5F9]">
                    {result.vocabSize}
                  </div>
                </div>
                <div className="rounded-lg bg-[#080B0F] p-3">
                  <div className="text-xs text-[#A7B0BB]">Output Pieces</div>
                  <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#16C784]">
                    {result.pieces.length}
                  </div>
                </div>
                <div className="rounded-lg bg-[#080B0F] p-3">
                  <div className="text-xs text-[#A7B0BB]">Chars / Piece</div>
                  <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[#268BFF]">
                    {result.compressionRatio}x
                  </div>
                </div>
              </div>

              <div>
                <div className="mb-2 text-xs font-medium text-[#A7B0BB]">Split Pieces & IDs</div>
                <div className="flex flex-wrap gap-1.5 rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs">
                  {result.pieces.map((p, idx) => (
                    <span
                      key={`${p.id}-${idx}`}
                      className="inline-flex items-center gap-1 rounded border border-[#26343C] bg-[#111820] px-1.5 py-0.5 text-[#F1F5F9]"
                    >
                      <span>{p.piece === ' ' ? '␣' : p.piece}</span>
                      <span className="text-[10px] text-[#268BFF]">{p.id}</span>
                    </span>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1 text-xs font-medium text-[#A7B0BB]">
                  Rebuilt Text (Round-Trip Check)
                </div>
                <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs text-[#16C784]">
                  {result.decoded}
                </div>
              </div>

              {result.mergesSample.length > 0 && (
                <div>
                  <div className="mb-1 text-xs font-medium text-[#A7B0BB]">
                    Learned BPE Merge Rules ({result.mergesCount} total)
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs text-[#A7B0BB] sm:grid-cols-3">
                    {result.mergesSample.map((m, i) => (
                      <div key={i} className="truncate">
                        {m}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
