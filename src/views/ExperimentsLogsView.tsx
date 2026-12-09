import { useState } from 'react';
import { AppStateSnapshot } from '../types';

interface ExperimentsLogsViewProps {
  state: AppStateSnapshot;
}

export function ExperimentsLogsView({ state }: ExperimentsLogsViewProps) {
  const [logFilter, setLogFilter] = useState<'all' | 'info' | 'success' | 'warning' | 'error'>('all');

  const filteredLogs = state.logs.filter((l) =>
    logFilter === 'all' ? true : l.level === logFilter
  );

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
          Experiments & System Logs
        </h1>
        <p className="mt-1 text-sm text-[#A7B0BB]">
          Complete history of every training run, optimization, evaluation, and workspace event.
        </p>
      </div>

      {/* Training Experiments Table */}
      <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
        <h2 className="mb-4 font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
          Training & Tuning Experiments ({state.trainingRuns.length})
        </h2>
        {state.trainingRuns.length === 0 ? (
          <p className="text-sm text-[#A7B0BB]">No experiments recorded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-[#26343C] text-xs text-[#A7B0BB]">
                  <th className="pb-2.5 font-medium">Model</th>
                  <th className="pb-2.5 font-medium">Run Type</th>
                  <th className="pb-2.5 font-medium">Dataset</th>
                  <th className="pb-2.5 font-medium">Status</th>
                  <th className="pb-2.5 text-right font-medium">Steps</th>
                  <th className="pb-2.5 text-right font-medium">Last Loss</th>
                  <th className="pb-2.5 text-right font-medium">Started</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#26343C]/60">
                {state.trainingRuns.map((run) => {
                  const lastMetric = run.metrics[run.metrics.length - 1];
                  return (
                    <tr key={run.id}>
                      <td className="py-2.5 pr-3 font-medium text-[#F1F5F9]">{run.modelName}</td>
                      <td className="py-2.5 pr-3 text-xs text-[#A7B0BB]">
                        {run.runType}
                        {run.method ? ` (${run.method})` : ''}
                      </td>
                      <td className="py-2.5 pr-3 text-xs text-[#A7B0BB]">{run.datasetName}</td>
                      <td className="py-2.5 pr-3 text-xs">
                        <span
                          className={
                            run.status === 'completed'
                              ? 'text-[#16C784]'
                              : run.status === 'running'
                                ? 'text-[#268BFF]'
                                : run.status === 'failed'
                                  ? 'text-red-400'
                                  : 'text-[#A7B0BB]'
                          }
                        >
                          {run.status}
                        </span>
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                        {run.currentStep} / {run.totalSteps}
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#16C784]">
                        {lastMetric ? lastMetric.trainLoss.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#A7B0BB]">
                        {new Date(run.startedAt).toLocaleString()}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* System Activity Logs */}
      <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
            System Logs ({filteredLogs.length})
          </h2>
          <div className="flex gap-1.5">
            {(['all', 'info', 'success', 'warning', 'error'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setLogFilter(lvl)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                  logFilter === lvl
                    ? 'bg-[#268BFF] text-white'
                    : 'border border-[#26343C] bg-[#080B0F] text-[#A7B0BB]'
                }`}
              >
                {lvl}
              </button>
            ))}
          </div>
        </div>

        {filteredLogs.length === 0 ? (
          <p className="text-sm text-[#A7B0BB]">No matching log entries.</p>
        ) : (
          <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
            {filteredLogs.map((log) => (
              <div
                key={log.id}
                className="flex flex-wrap items-baseline justify-between gap-2 rounded-lg border border-[#26343C] bg-[#080B0F] px-3.5 py-2.5 text-xs"
              >
                <div className="min-w-0 flex-1">
                  <span className="font-medium text-[#A7B0BB]">{log.area}</span>
                  <span className="mx-1.5 text-[#26343C]">·</span>
                  <span
                    className={
                      log.level === 'success'
                        ? 'text-[#16C784]'
                        : log.level === 'error'
                          ? 'text-red-400'
                          : log.level === 'warning'
                            ? 'text-amber-300'
                            : 'text-[#268BFF]'
                    }
                  >
                    {log.level}
                  </span>
                  <span className="mx-2 text-[#26343C]">—</span>
                  <span className="text-[#F1F5F9]">{log.message}</span>
                </div>
                <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#A7B0BB]">
                  {new Date(log.timestamp).toLocaleTimeString()}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
