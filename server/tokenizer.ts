export interface SerializedTokenizer {
  mode: 'char' | 'word' | 'bpe';
  vocab: string[];
  merges: Array<[string, string]>;
}

export interface TokenPiece {
  id: number;
  piece: string;
}

export class NexoraTokenizer {
  public readonly mode: 'char' | 'word' | 'bpe';
  public readonly vocab: string[];
  public readonly tokenToId: Map<string, number>;
  public readonly merges: Array<[string, string]>;

  constructor(serialized: SerializedTokenizer) {
    this.mode = serialized.mode;
    this.vocab = serialized.vocab;
    this.merges = serialized.merges;
    this.tokenToId = new Map<string, number>();
    this.vocab.forEach((tok, idx) => this.tokenToId.set(tok, idx));
  }

  public get vocabSize(): number {
    return this.vocab.length;
  }

  public toJSON(): SerializedTokenizer {
    return {
      mode: this.mode,
      vocab: this.vocab,
      merges: this.merges,
    };
  }

  public static train(
    text: string,
    mode: 'char' | 'word' | 'bpe',
    targetVocabSize: number = 256
  ): NexoraTokenizer {
    const cleanText = text.length > 0 ? text : ' ';

    if (mode === 'char') {
      const unique = Array.from(new Set(Array.from(cleanText))).sort();
      const vocab = ['<unk>', '<pad>', ...unique];
      return new NexoraTokenizer({ mode: 'char', vocab, merges: [] });
    }

    if (mode === 'word') {
      const pieces = cleanText.match(/[a-zA-Z0-9_]+|\s+|[^\sa-zA-Z0-9_]/g) ?? [' '];
      const counts = new Map<string, number>();
      for (const p of pieces) {
        counts.set(p, (counts.get(p) ?? 0) + 1);
      }
      const sorted = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, Math.max(16, targetVocabSize - 2))
        .map(([w]) => w);
      const vocab = ['<unk>', '<pad>', ...sorted];
      return new NexoraTokenizer({ mode: 'word', vocab, merges: [] });
    }

    // Real Byte-Pair Encoding (BPE) training on characters -> subwords
    const words = cleanText.match(/\S+\s?/g) ?? [cleanText];
    const wordFreq = new Map<string, number>();
    for (const w of words) {
      wordFreq.set(w, (wordFreq.get(w) ?? 0) + 1);
    }

    const baseChars = Array.from(new Set(Array.from(cleanText))).sort();
    const vocab: string[] = ['<unk>', '<pad>', ...baseChars];
    const merges: Array<[string, string]> = [];

    // Represent each unique word as array of symbols
    let wordSymbols: Array<{ symbols: string[]; freq: number }> = [];
    for (const [w, freq] of wordFreq.entries()) {
      wordSymbols.push({ symbols: Array.from(w), freq });
    }

    const maxVocab = Math.max(vocab.length, Math.min(targetVocabSize, 1024));
    while (vocab.length < maxVocab) {
      const pairCounts = new Map<string, { pair: [string, string]; count: number }>();
      for (const entry of wordSymbols) {
        const syms = entry.symbols;
        for (let i = 0; i < syms.length - 1; i++) {
          const key = `${syms[i]}\u0000${syms[i + 1]}`;
          const existing = pairCounts.get(key);
          if (existing) {
            existing.count += entry.freq;
          } else {
            pairCounts.set(key, { pair: [syms[i], syms[i + 1]], count: entry.freq });
          }
        }
      }

      if (pairCounts.size === 0) break;

      let best: { pair: [string, string]; count: number } | null = null;
      for (const item of pairCounts.values()) {
        if (!best || item.count > best.count) {
          best = item;
        }
      }
      if (!best || best.count < 2) break;

      const [a, b] = best.pair;
      const merged = a + b;
      merges.push([a, b]);
      if (!vocab.includes(merged)) {
        vocab.push(merged);
      }

      wordSymbols = wordSymbols.map((entry) => {
        const syms = entry.symbols;
        const next: string[] = [];
        let i = 0;
        while (i < syms.length) {
          if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) {
            next.push(merged);
            i += 2;
          } else {
            next.push(syms[i]);
            i += 1;
          }
        }
        return { symbols: next, freq: entry.freq };
      });
    }

    return new NexoraTokenizer({ mode: 'bpe', vocab, merges });
  }

  public tokenizePieces(text: string): TokenPiece[] {
    const unkId = this.tokenToId.get('<unk>') ?? 0;

    if (this.mode === 'char') {
      return Array.from(text).map((ch) => ({
        id: this.tokenToId.get(ch) ?? unkId,
        piece: ch,
      }));
    }

    if (this.mode === 'word') {
      const parts = text.match(/[a-zA-Z0-9_]+|\s+|[^\sa-zA-Z0-9_]/g) ?? [];
      return parts.map((p) => ({
        id: this.tokenToId.get(p) ?? unkId,
        piece: p,
      }));
    }

    // BPE encoding applying learned merge order
    const words = text.match(/\S+\s?/g) ?? [];
    const output: TokenPiece[] = [];
    const mergeRank = new Map<string, number>();
    this.merges.forEach(([a, b], idx) => mergeRank.set(`${a}\u0000${b}`, idx));

    for (const w of words) {
      let syms = Array.from(w);
      while (syms.length > 1) {
        let bestIdx = -1;
        let bestRank = Infinity;
        for (let i = 0; i < syms.length - 1; i++) {
          const rank = mergeRank.get(`${syms[i]}\u0000${syms[i + 1]}`);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestIdx = i;
          }
        }
        if (bestIdx === -1) break;
        const merged = syms[bestIdx] + syms[bestIdx + 1];
        syms = [...syms.slice(0, bestIdx), merged, ...syms.slice(bestIdx + 2)];
      }
      for (const s of syms) {
        output.push({
          id: this.tokenToId.get(s) ?? unkId,
          piece: s,
        });
      }
    }
    return output;
  }

  public encode(text: string): number[] {
    return this.tokenizePieces(text).map((p) => p.id);
  }

  public decode(ids: number[]): string {
    return ids
      .map((id) => {
        const tok = this.vocab[id];
        if (!tok || tok === '<pad>' || tok === '<unk>') return '';
        return tok;
      })
      .join('');
  }
}
