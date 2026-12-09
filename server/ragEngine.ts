import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { extractText } from 'unpdf';
import { VECTORS_DIR } from './storage.ts';

export interface VectorChunk {
  id: string;
  documentId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  vector: number[]; // L2-normalized 256-dim dense hashed subword + word projection
}

export interface VectorIndexFile {
  collectionId: string;
  chunks: VectorChunk[];
}

const EMBED_DIM = 256;

function hashString(str: string, seed: number): number {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

export function embedText(text: string): number[] {
  const vec = new Float64Array(EMBED_DIM);
  const lower = text.toLowerCase();
  const words = lower.match(/[a-z0-9]{2,}/g) ?? [];

  // Word unigrams + bigrams + character 3-grams projected via signed random hashing
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const h1 = hashString(w, 2166136261);
    const idx1 = h1 % EMBED_DIM;
    const sign1 = (h1 & 1) === 0 ? 1 : -1;
    vec[idx1] += sign1 * 1.5;

    if (i < words.length - 1) {
      const bigram = `${w}_${words[i + 1]}`;
      const hb = hashString(bigram, 1315423911);
      vec[hb % EMBED_DIM] += ((hb & 1) === 0 ? 1 : -1) * 1.2;
    }

    // Character 3-grams for fuzzy/morphological matching
    for (let j = 0; j <= w.length - 3; j++) {
      const tri = w.slice(j, j + 3);
      const ht = hashString(tri, 987654321);
      vec[ht % EMBED_DIM] += ((ht & 1) === 0 ? 1 : -1) * 0.4;
    }
  }

  let normSq = 0;
  for (let i = 0; i < EMBED_DIM; i++) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  const out = new Array<number>(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) {
    out[i] = norm > 1e-8 ? vec[i] / norm : 0;
  }
  return out;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

export function splitIntoChunks(text: string, chunkSize: number, overlap: number): string[] {
  const clean = text.replace(/\r\n/g, '\n').replace(/\s+/g, ' ').trim();
  if (!clean) return [];
  const safeSize = Math.max(80, Math.min(2000, chunkSize));
  const safeOverlap = Math.max(0, Math.min(safeSize - 20, overlap));
  const chunks: string[] = [];

  let start = 0;
  while (start < clean.length) {
    let end = Math.min(clean.length, start + safeSize);
    // Snap to nearest sentence or word boundary when not at end
    if (end < clean.length) {
      const lastPeriod = clean.lastIndexOf('. ', end);
      if (lastPeriod > start + safeSize * 0.5) {
        end = lastPeriod + 1;
      } else {
        const lastSpace = clean.lastIndexOf(' ', end);
        if (lastSpace > start + safeSize * 0.5) {
          end = lastSpace;
        }
      }
    }
    const piece = clean.slice(start, end).trim();
    if (piece.length > 0) chunks.push(piece);
    if (end >= clean.length) break;
    start = Math.max(start + 1, end - safeOverlap);
  }
  return chunks;
}

export async function extractDocumentText(
  filename: string,
  buffer: Buffer
): Promise<{ text: string; format: 'pdf' | 'txt' | 'csv' }> {
  const ext = path.extname(filename).toLowerCase();
  if (ext === '.pdf') {
    const uint8 = new Uint8Array(buffer);
    const result = await extractText(uint8, { mergePages: true });
    const text = Array.isArray(result.text) ? result.text.join('\n') : String(result.text ?? '');
    if (!text.trim()) {
      throw new Error('Could not extract readable text from this PDF file (it may be scanned images).');
    }
    return { text, format: 'pdf' };
  }
  if (ext === '.csv') {
    return { text: buffer.toString('utf-8'), format: 'csv' };
  }
  return { text: buffer.toString('utf-8'), format: 'txt' };
}

export function loadVectorIndex(collectionId: string): VectorIndexFile {
  const filePath = path.join(VECTORS_DIR, `${collectionId}.json`);
  if (!fs.existsSync(filePath)) {
    return { collectionId, chunks: [] };
  }
  return JSON.parse(fs.readFileSync(filePath, 'utf-8')) as VectorIndexFile;
}

export function saveVectorIndex(index: VectorIndexFile): void {
  if (!fs.existsSync(VECTORS_DIR)) {
    fs.mkdirSync(VECTORS_DIR, { recursive: true });
  }
  const filePath = path.join(VECTORS_DIR, `${index.collectionId}.json`);
  const tmp = `${filePath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(index), 'utf-8');
  fs.renameSync(tmp, filePath);
}

export function deleteVectorIndex(collectionId: string): void {
  const filePath = path.join(VECTORS_DIR, `${collectionId}.json`);
  if (fs.existsSync(filePath)) {
    fs.unlinkSync(filePath);
  }
}

export function addDocumentToIndex(
  collectionId: string,
  filename: string,
  text: string,
  chunkSize: number,
  chunkOverlap: number
): { documentId: string; chunkCount: number } {
  const index = loadVectorIndex(collectionId);
  const documentId = crypto.randomUUID();
  const pieces = splitIntoChunks(text, chunkSize, chunkOverlap);
  pieces.forEach((piece, idx) => {
    index.chunks.push({
      id: crypto.randomUUID(),
      documentId,
      filename,
      chunkIndex: idx + 1,
      text: piece,
      vector: embedText(piece),
    });
  });
  saveVectorIndex(index);
  return { documentId, chunkCount: pieces.length };
}

export function searchCollection(
  collectionId: string,
  query: string,
  topK = 4
): Array<{
  chunkId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  score: number;
}> {
  const index = loadVectorIndex(collectionId);
  if (index.chunks.length === 0) return [];
  const qVec = embedText(query);
  const qTerms = new Set((query.toLowerCase().match(/[a-z0-9]{2,}/g) ?? []));

  const scored = index.chunks.map((chunk) => {
    const cos = cosineSimilarity(qVec, chunk.vector);
    // Keyword overlap bonus for exact term precision
    const cTerms = new Set(chunk.text.toLowerCase().match(/[a-z0-9]{2,}/g) ?? []);
    let overlapCount = 0;
    for (const t of qTerms) {
      if (cTerms.has(t)) overlapCount++;
    }
    const lexicalBonus = qTerms.size > 0 ? (overlapCount / qTerms.size) * 0.35 : 0;
    const score = Math.min(0.999, Math.max(0, cos * 0.75 + lexicalBonus));
    return {
      chunkId: chunk.id,
      filename: chunk.filename,
      chunkIndex: chunk.chunkIndex,
      text: chunk.text,
      score,
    };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, Math.max(1, Math.min(10, topK)));
}

export function synthesizeGroundedAnswer(
  query: string,
  hits: Array<{ filename: string; chunkIndex: number; text: string; score: number }>
): string {
  if (hits.length === 0) {
    return 'No matching passages were found in the uploaded documents for this question.';
  }

  const qTerms = new Set((query.toLowerCase().match(/[a-z0-9]{3,}/g) ?? []));
  const rankedSentences: Array<{ sentence: string; ref: string; score: number }> = [];

  hits.forEach((hit, idx) => {
    const sentences = hit.text
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 12);

    for (const s of sentences) {
      const sTerms = new Set(s.toLowerCase().match(/[a-z0-9]{3,}/g) ?? []);
      let overlap = 0;
      for (const t of qTerms) {
        if (sTerms.has(t)) overlap++;
      }
      const score = hit.score + (qTerms.size > 0 ? overlap / qTerms.size : 0);
      rankedSentences.push({
        sentence: s,
        ref: `[${hit.filename} #${hit.chunkIndex}]`,
        score,
      });
    }
    if (sentences.length === 0) {
      rankedSentences.push({
        sentence: hit.text.slice(0, 220),
        ref: `[${hit.filename} #${hit.chunkIndex}]`,
        score: hit.score,
      });
    }
    if (idx >= 3) return;
  });

  rankedSentences.sort((a, b) => b.score - a.score);
  const chosen = rankedSentences.slice(0, 3);
  return chosen.map((c) => `${c.sentence} ${c.ref}`).join('\n\n');
}

export function evaluateRetrieval(
  collectionId: string,
  cases: Array<{ query: string; expectedTerm: string }>,
  topK = 3
): {
  hitRate: number;
  mrr: number;
  results: Array<{ query: string; expectedTerm: string; hit: boolean; rank: number | null; topScore: number }>;
} {
  let hits = 0;
  let reciprocalSum = 0;
  const results = cases.map((c) => {
    const found = searchCollection(collectionId, c.query, topK);
    const term = c.expectedTerm.trim().toLowerCase();
    let foundRank: number | null = null;
    for (let i = 0; i < found.length; i++) {
      if (found[i].text.toLowerCase().includes(term)) {
        foundRank = i + 1;
        break;
      }
    }
    const isHit = foundRank !== null;
    if (isHit && foundRank !== null) {
      hits += 1;
      reciprocalSum += 1 / foundRank;
    }
    return {
      query: c.query,
      expectedTerm: c.expectedTerm,
      hit: isHit,
      rank: foundRank,
      topScore: found[0]?.score ?? 0,
    };
  });

  const n = Math.max(1, cases.length);
  return {
    hitRate: hits / n,
    mrr: reciprocalSum / n,
    results,
  };
}
