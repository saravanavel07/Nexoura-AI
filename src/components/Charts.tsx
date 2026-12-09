import { useState } from 'react';
import { TrainingStepMetric } from '../types';

interface LossCurveChartProps {
  metrics: TrainingStepMetric[];
  height?: number;
}

export function LossCurveChart({ metrics, height = 220 }: LossCurveChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (metrics.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-lg border border-[#26343C] bg-[#080B0F] text-sm text-[#A7B0BB]"
      >
        Start a training run to see live loss progress here.
      </div>
    );
  }

  const width = 640;
  const pad = { top: 18, right: 20, bottom: 30, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allValues = metrics.flatMap((m) =>
    m.valLoss !== null ? [m.trainLoss, m.valLoss] : [m.trainLoss]
  );
  const minVal = Math.max(0, Math.min(...allValues) * 0.9);
  const maxVal = Math.max(...allValues) * 1.05 || 1;
  const range = Math.max(0.05, maxVal - minVal);

  const getX = (idx: number) =>
    metrics.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (metrics.length - 1)) * plotW;
  const getY = (val: number) => pad.top + plotH - ((val - minVal) / range) * plotH;

  const trainPath = metrics
    .map((m, idx) => `${idx === 0 ? 'M' : 'L'} ${getX(idx).toFixed(1)} ${getY(m.trainLoss).toFixed(1)}`)
    .join(' ');

  const valPoints = metrics
    .map((m, idx) => (m.valLoss !== null ? { idx, val: m.valLoss } : null))
    .filter((p): p is { idx: number; val: number } => p !== null);

  const valPath = valPoints
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(p.idx).toFixed(1)} ${getY(p.val).toFixed(1)}`)
    .join(' ');

  const activePoint = hoverIdx !== null && metrics[hoverIdx] ? metrics[hoverIdx] : metrics[metrics.length - 1];
  const activeIdx = hoverIdx !== null && metrics[hoverIdx] ? hoverIdx : metrics.length - 1;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-[#A7B0BB]">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-4 rounded-sm bg-[#16C784]" />
            Training Loss
          </span>
          {valPoints.length > 0 && (
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded-sm bg-[#268BFF]" />
              Validation Loss
            </span>
          )}
        </div>
        <div className="font-mono tabular-nums text-[#F1F5F9]">
          Step {activePoint.step} · Epoch {activePoint.epoch} · Train {activePoint.trainLoss.toFixed(4)}
          {activePoint.valLoss !== null ? ` · Val ${activePoint.valLoss.toFixed(4)}` : ''}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full overflow-visible rounded-lg border border-[#26343C] bg-[#080B0F]"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = pad.top + plotH * frac;
          const labelVal = maxVal - range * frac;
          return (
            <g key={frac}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#1B252C" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-[#A7B0BB] font-mono text-[10px]"
              >
                {labelVal.toFixed(2)}
              </text>
            </g>
          );
        })}

        <path d={trainPath} fill="none" stroke="#16C784" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#268BFF"
            strokeWidth="2"
            strokeDasharray="4 3"
            strokeLinecap="round"
          />
        )}

        {/* Interactive hover targets */}
        {metrics.map((m, idx) => {
          const cx = getX(idx);
          const cy = getY(m.trainLoss);
          return (
            <g key={m.step}>
              <circle
                cx={cx}
                cy={cy}
                r={hoverIdx === idx ? 4.5 : 2.5}
                fill={hoverIdx === idx ? '#F1F5F9' : '#16C784'}
              />
              <rect
                x={cx - Math.max(6, plotW / (metrics.length * 2))}
                y={pad.top}
                width={Math.max(12, plotW / Math.max(1, metrics.length))}
                height={plotH}
                fill="transparent"
                onMouseEnter={() => setHoverIdx(idx)}
              />
            </g>
          );
        })}

        {hoverIdx !== null && (
          <line
            x1={getX(activeIdx)}
            y1={pad.top}
            x2={getX(activeIdx)}
            y2={pad.top + plotH}
            stroke="#26343C"
            strokeDasharray="3 3"
          />
        )}
      </svg>
    </div>
  );
}

interface BarItem {
  label: string;
  value: number;
  secondaryValue?: number;
  unit?: string;
}

export function BarMetricChart({
  items,
  emptyText = 'No evaluated models yet.',
  primaryLabel = 'Value',
}: {
  items: BarItem[];
  emptyText?: string;
  primaryLabel?: string;
}) {
  if (items.length === 0) {
    return (
      <div className="flex h-[220px] items-center justify-center rounded-lg border border-[#26343C] bg-[#080B0F] text-sm text-[#A7B0BB]">
        {emptyText}
      </div>
    );
  }

  const maxVal = Math.max(...items.map((i) => i.value), 1);

  return (
    <div className="space-y-3 rounded-lg border border-[#26343C] bg-[#080B0F] p-4">
      <div className="flex items-center justify-between text-xs text-[#A7B0BB]">
        <span>{primaryLabel}</span>
        <span>Lower perplexity / higher throughput</span>
      </div>
      <div className="space-y-3">
        {items.slice(0, 6).map((item) => {
          const pct = Math.max(6, Math.min(100, (item.value / maxVal) * 100));
          return (
            <div key={item.label} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="truncate pr-3 font-medium text-[#F1F5F9]">{item.label}</span>
                <span className="font-mono tabular-nums text-[#A7B0BB]">
                  {item.value.toLocaleString()} {item.unit ?? ''}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-sm bg-[#111820]">
                <div
                  className="h-full rounded-sm bg-[#268BFF] transition-all duration-200"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
