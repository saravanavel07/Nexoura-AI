import { useRef, useState, type ChangeEvent } from 'react';
import { Upload, Volume2, Mic, Search } from 'lucide-react';
import { AppStateSnapshot } from '../types';

interface MultimodalStudioViewProps {
  state: AppStateSnapshot;
  onRefresh: () => Promise<void>;
}

interface IndexedImageItem {
  id: string;
  name: string;
  caption: string;
  dataUrl: string;
  width: number;
  height: number;
  dominantColors: string[];
  avgBrightness: number;
}

export function MultimodalStudioView({ state, onRefresh }: MultimodalStudioViewProps) {
  const [tab, setTab] = useState<'text' | 'image' | 'image-text' | 'audio'>('text');

  // Text generation
  const [textModelId, setTextModelId] = useState(state.models[0]?.id ?? '');
  const [textPrompt, setTextPrompt] = useState('Nexora');
  const [textOut, setTextOut] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Image understanding
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [imageStats, setImageStats] = useState<{
    name: string;
    width: number;
    height: number;
    aspect: string;
    brightness: number;
    contrast: number;
    colors: string[];
  } | null>(null);

  // Image-text search
  const [gallery, setGallery] = useState<IndexedImageItem[]>([]);
  const [newImgCaption, setNewImgCaption] = useState('');
  const [imgSearchQuery, setImgSearchQuery] = useState('');

  // Audio & speech
  const [audioStats, setAudioStats] = useState<{
    name: string;
    durationSec: number;
    sampleRate: number;
    channels: number;
    peakLevel: number;
  } | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [ttsText, setTtsText] = useState('Hello from Nexora AI Lab local speech output.');
  const [transcript, setTranscript] = useState('');
  const [listening, setListening] = useState(false);

  const handleGenerateText = async () => {
    const id = textModelId || state.models[0]?.id;
    if (!id) return;
    setBusy(true);
    try {
      const res = await fetch(`/api/models/${id}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: textPrompt, maxTokens: 56, temperature: 0.8 }),
      });
      const data = await res.json();
      setTextOut(data.text ?? data.error);
    } finally {
      setBusy(false);
    }
  };

  const analyzeImageFile = async (file: File, addToGallery = false) => {
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const img = new Image();
      img.onload = async () => {
        const canvas = document.createElement('canvas');
        const sampleW = Math.min(128, img.width);
        const sampleH = Math.min(128, img.height);
        canvas.width = sampleW;
        canvas.height = sampleH;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(img, 0, 0, sampleW, sampleH);
        const pixels = ctx.getImageData(0, 0, sampleW, sampleH).data;

        let lumSum = 0;
        const lums: number[] = [];
        const colorBuckets = new Map<string, number>();

        for (let i = 0; i < pixels.length; i += 4) {
          const r = pixels[i];
          const g = pixels[i + 1];
          const b = pixels[i + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          lumSum += lum;
          lums.push(lum);

          const qr = Math.round(r / 32) * 32;
          const qg = Math.round(g / 32) * 32;
          const qb = Math.round(b / 32) * 32;
          const hex = `#${[qr, qg, qb].map((v) => Math.min(255, v).toString(16).padStart(2, '0')).join('')}`;
          colorBuckets.set(hex, (colorBuckets.get(hex) ?? 0) + 1);
        }

        const avgBrightness = Math.round((lumSum / lums.length / 255) * 100);
        const meanLum = lumSum / lums.length;
        const variance = lums.reduce((acc, v) => acc + (v - meanLum) ** 2, 0) / lums.length;
        const contrast = Math.round((Math.sqrt(variance) / 128) * 100);
        const colors = Array.from(colorBuckets.entries())
          .sort((a, b) => b[1] - a[1])
          .slice(0, 5)
          .map(([c]) => c);

        const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
        const d = gcd(img.width, img.height);
        const aspect = `${img.width / d}:${img.height / d}`;

        if (addToGallery) {
          setGallery((prev) => [
            {
              id: crypto.randomUUID(),
              name: file.name,
              caption: newImgCaption.trim() || file.name.replace(/\.[^/.]+$/, ''),
              dataUrl,
              width: img.width,
              height: img.height,
              dominantColors: colors,
              avgBrightness,
            },
            ...prev,
          ]);
          setNewImgCaption('');
        } else {
          setImagePreview(dataUrl);
          setImageStats({
            name: file.name,
            width: img.width,
            height: img.height,
            aspect,
            brightness: avgBrightness,
            contrast,
            colors,
          });
        }

        await fetch('/api/multimodal/assets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            modality: 'image',
            name: file.name,
            mimeType: file.type || 'image/*',
            sizeBytes: file.size,
            summary: `${img.width}x${img.height} (${aspect}), ${avgBrightness}% brightness`,
            metadata: { width: img.width, height: img.height, brightness: avgBrightness },
          }),
        });
        await onRefresh();
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  const handleAudioUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const arrayBuf = await file.arrayBuffer();
    const AudioCtx = window.AudioContext;
    const ctx = new AudioCtx();
    const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    const channelData = decoded.getChannelData(0);

    let peak = 0;
    for (let i = 0; i < channelData.length; i++) {
      const a = Math.abs(channelData[i]);
      if (a > peak) peak = a;
    }

    setAudioStats({
      name: file.name,
      durationSec: Number(decoded.duration.toFixed(2)),
      sampleRate: decoded.sampleRate,
      channels: decoded.numberOfChannels,
      peakLevel: Math.round(peak * 100),
    });

    // Draw waveform
    const canvas = waveCanvasRef.current;
    if (canvas) {
      const c2d = canvas.getContext('2d');
      if (c2d) {
        const w = canvas.width;
        const h = canvas.height;
        c2d.clearRect(0, 0, w, h);
        c2d.fillStyle = '#080B0F';
        c2d.fillRect(0, 0, w, h);
        c2d.strokeStyle = '#16C784';
        c2d.lineWidth = 1.5;
        c2d.beginPath();
        const step = Math.max(1, Math.floor(channelData.length / w));
        for (let x = 0; x < w; x++) {
          let min = 1;
          let max = -1;
          for (let j = 0; j < step; j++) {
            const v = channelData[x * step + j] ?? 0;
            if (v < min) min = v;
            if (v > max) max = v;
          }
          c2d.moveTo(x, ((1 + min) * h) / 2);
          c2d.lineTo(x, ((1 + max) * h) / 2);
        }
        c2d.stroke();
      }
    }

    await fetch('/api/multimodal/assets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modality: 'audio',
        name: file.name,
        mimeType: file.type || 'audio/*',
        sizeBytes: file.size,
        summary: `${decoded.duration.toFixed(1)}s · ${decoded.sampleRate} Hz · ${decoded.numberOfChannels} ch`,
        metadata: { durationSec: Number(decoded.duration.toFixed(2)), sampleRate: decoded.sampleRate },
      }),
    });
    await onRefresh();
  };

  const handleSpeak = () => {
    if (!('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(ttsText);
    window.speechSynthesis.speak(utter);
  };

  const handleListenMic = () => {
    const win = window as unknown as {
      SpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        start: () => void;
      };
      webkitSpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        start: () => void;
      };
    };
    const Rec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!Rec) {
      setTranscript('Live browser speech recognition is not supported in this browser window.');
      return;
    }
    const recognition = new Rec();
    recognition.lang = 'en-US';
    recognition.interimResults = false;
    setListening(true);
    recognition.onresult = (event) => {
      const text = event.results[0]?.[0]?.transcript ?? '';
      setTranscript((prev) => (prev ? `${prev} ${text}` : text));
    };
    recognition.onend = () => setListening(false);
    recognition.start();
  };

  const scoredGallery = gallery
    .map((item) => {
      const qWords = imgSearchQuery.toLowerCase().match(/\w+/g) ?? [];
      const cWords = item.caption.toLowerCase().match(/\w+/g) ?? [];
      const hits = qWords.filter((w) => cWords.some((cw) => cw.includes(w))).length;
      return {
        ...item,
        matchScore: qWords.length > 0 ? hits / qWords.length : 1,
      };
    })
    .sort((a, b) => b.matchScore - a.matchScore);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Multimodal AI Studio
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Work with text, images, image-caption matching, and audio tools with clear hardware
          requirements.
        </p>
      </div>

      {/* Tabs */}
      <div className="flex flex-wrap gap-2 border-b border-[#26343C] pb-3">
        {[
          { id: 'text' as const, label: 'Text Studio' },
          { id: 'image' as const, label: 'Image Understanding' },
          { id: 'image-text' as const, label: 'Image-Text Matching' },
          { id: 'audio' as const, label: 'Audio & Speech' },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
              tab === t.id
                ? 'bg-[#16C784] text-[#080B0F]'
                : 'border border-[#26343C] bg-[#111820] text-[#A7B0BB] hover:text-[#F1F5F9]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'text' && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-6">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Local Text Generation
            </h2>
            <p className="text-xs text-[#A7B0BB]">
              Hardware Requirement: Standard CPU · 50 MB RAM · Runs directly on saved Nexora
              checkpoints.
            </p>
            <select
              value={textModelId || state.models[0]?.id || ''}
              onChange={(e) => setTextModelId(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-sm text-[#F1F5F9]"
            >
              {state.models.length === 0 && <option value="">No trained models available</option>}
              {state.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
            <textarea
              rows={4}
              value={textPrompt}
              onChange={(e) => setTextPrompt(e.target.value)}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-3 text-sm text-[#F1F5F9]"
            />
            <button
              type="button"
              disabled={busy || state.models.length === 0}
              onClick={handleGenerateText}
              className="rounded-lg bg-[#16C784] px-4 py-2 text-sm font-semibold text-[#080B0F] disabled:opacity-50"
            >
              {busy ? 'Running...' : 'Generate Text'}
            </button>
          </div>
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-6">
            <h3 className="text-xs font-medium text-[#A7B0BB]">Output</h3>
            <p className="mt-3 whitespace-pre-wrap font-mono text-sm text-[#F1F5F9]">
              {textOut ?? 'Select a model and click Generate Text to see output.'}
            </p>
          </div>
        </div>
      )}

      {tab === 'image' && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Image Inspector
            </h2>
            <p className="text-xs text-[#A7B0BB]">
              Local pixel, color palette, brightness, and contrast analysis. Note: Heavy vision-LLM
              captioning requires a 6+ GB VRAM GPU runtime.
            </p>
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-[#26343C] bg-[#080B0F] px-4 py-6 text-xs text-[#A7B0BB] hover:border-[#16C784]">
              <Upload className="h-4 w-4 text-[#16C784]" />
              <span>Upload PNG, JPG, or WebP image</span>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void analyzeImageFile(f, false);
                }}
                className="hidden"
              />
            </label>
          </div>
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
            {imageStats && imagePreview ? (
              <div className="grid gap-4 sm:grid-cols-2">
                <img
                  src={imagePreview}
                  alt={imageStats.name}
                  className="max-h-60 w-full rounded-lg border border-[#26343C] object-contain bg-[#080B0F]"
                />
                <div className="space-y-3 text-xs">
                  <div className="font-medium text-[#F1F5F9]">{imageStats.name}</div>
                  <div className="flex justify-between text-[#A7B0BB]">
                    <span>Dimensions</span>
                    <span className="font-mono text-[#F1F5F9]">
                      {imageStats.width} × {imageStats.height} ({imageStats.aspect})
                    </span>
                  </div>
                  <div className="flex justify-between text-[#A7B0BB]">
                    <span>Average Brightness</span>
                    <span className="font-mono text-[#16C784]">{imageStats.brightness}%</span>
                  </div>
                  <div className="flex justify-between text-[#A7B0BB]">
                    <span>Contrast Spread</span>
                    <span className="font-mono text-[#268BFF]">{imageStats.contrast}%</span>
                  </div>
                  <div>
                    <div className="mb-1.5 text-[#A7B0BB]">Dominant Colors</div>
                    <div className="flex gap-2">
                      {imageStats.colors.map((c) => (
                        <div key={c} className="text-center">
                          <div
                            className="h-6 w-8 rounded border border-[#26343C]"
                            style={{ backgroundColor: c }}
                          />
                          <div className="mt-1 font-mono text-[10px] text-[#A7B0BB]">{c}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-sm text-[#A7B0BB]">Upload an image to inspect its properties.</p>
            )}
          </div>
        </div>
      )}

      {tab === 'image-text' && (
        <div className="space-y-5 rounded-xl border border-[#26343C] bg-[#111820] p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Image-Text Indexing & Search
              </h2>
              <p className="text-xs text-[#A7B0BB]">
                Add images with descriptions and search them by keywords.
              </p>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <input
              type="text"
              value={newImgCaption}
              onChange={(e) => setNewImgCaption(e.target.value)}
              placeholder="Describe the image before uploading..."
              className="rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#F1F5F9]"
            />
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2 text-xs text-[#16C784] hover:border-[#16C784]">
              <Upload className="h-3.5 w-3.5" />
              <span>Add Image to Index</span>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void analyzeImageFile(f, true);
                }}
                className="hidden"
              />
            </label>
            <div className="flex items-center gap-2 rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-2">
              <Search className="h-3.5 w-3.5 text-[#A7B0BB]" />
              <input
                type="text"
                value={imgSearchQuery}
                onChange={(e) => setImgSearchQuery(e.target.value)}
                placeholder="Search indexed images..."
                className="w-full bg-transparent text-xs text-[#F1F5F9] focus:outline-none"
              />
            </div>
          </div>

          {scoredGallery.length === 0 ? (
            <p className="text-xs text-[#A7B0BB]">No images indexed in this session yet.</p>
          ) : (
            <div className="grid gap-4 sm:grid-cols-3">
              {scoredGallery.map((item) => (
                <div
                  key={item.id}
                  className="overflow-hidden rounded-lg border border-[#26343C] bg-[#080B0F]"
                >
                  <img
                    src={item.dataUrl}
                    alt={item.caption}
                    className="h-36 w-full object-cover"
                  />
                  <div className="p-3 text-xs">
                    <div className="font-medium text-[#F1F5F9]">{item.caption}</div>
                    <div className="mt-1 font-mono text-[#16C784]">
                      Match {(item.matchScore * 100).toFixed(0)}% · {item.width}×{item.height}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === 'audio' && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Audio Waveform & Properties
            </h2>
            <p className="text-xs text-[#A7B0BB]">
              Inspect WAV/MP3/OGG duration, sample rate, and waveform locally. Offline Whisper
              model transcription requires a Python + PyTorch runtime with 2+ GB RAM.
            </p>
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-[#26343C] bg-[#080B0F] px-4 py-4 text-xs text-[#A7B0BB] hover:border-[#268BFF]">
              <Upload className="h-4 w-4 text-[#268BFF]" />
              <span>Upload Audio File</span>
              <input type="file" accept="audio/*" onChange={handleAudioUpload} className="hidden" />
            </label>
            <canvas
              ref={waveCanvasRef}
              width={480}
              height={100}
              className="w-full rounded-lg border border-[#26343C] bg-[#080B0F]"
            />
            {audioStats && (
              <div className="flex flex-wrap gap-4 font-mono text-xs text-[#F1F5F9] tabular-nums">
                <span>{audioStats.durationSec}s</span>
                <span>{audioStats.sampleRate} Hz</span>
                <span>{audioStats.channels} ch</span>
                <span>Peak {audioStats.peakLevel}%</span>
              </div>
            )}
          </div>

          <div className="space-y-4 rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Speech Synthesis & Microphone Input
            </h2>
            <div>
              <label className="mb-1 block text-xs text-[#A7B0BB]">Text to Read Aloud</label>
              <textarea
                rows={3}
                value={ttsText}
                onChange={(e) => setTtsText(e.target.value)}
                className="w-full rounded-lg border border-[#26343C] bg-[#080B0F] p-2.5 text-xs text-[#F1F5F9]"
              />
              <button
                type="button"
                onClick={handleSpeak}
                className="mt-2 inline-flex items-center gap-1.5 rounded-lg bg-[#268BFF] px-3.5 py-2 text-xs font-semibold text-white"
              >
                <Volume2 className="h-3.5 w-3.5" />
                Speak Text
              </button>
            </div>

            <div className="border-t border-[#26343C] pt-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs text-[#A7B0BB]">Browser Speech-to-Text</span>
                <button
                  type="button"
                  onClick={handleListenMic}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#26343C] bg-[#080B0F] px-3 py-1.5 text-xs text-[#16C784]"
                >
                  <Mic className="h-3.5 w-3.5" />
                  {listening ? 'Listening...' : 'Dictate'}
                </button>
              </div>
              <div className="min-h-[64px] rounded-lg border border-[#26343C] bg-[#080B0F] p-3 font-mono text-xs text-[#F1F5F9]">
                {transcript || 'Click Dictate to transcribe spoken words using browser audio.'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
