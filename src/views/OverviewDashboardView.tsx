import { ArrowRight } from 'lucide-react';
import { AppStateSnapshot, NavSectionId, SystemStatus } from '../types';
import { BarMetricChart, LossCurveChart } from '../components/Charts';

interface OverviewDashboardViewProps {
  state: AppStateSnapshot;
  systemStatus: SystemStatus | null;
  onNavigate: (section: NavSectionId) => void;
}

export function OverviewDashboardView({
  state,
  systemStatus,
  onNavigate,
}: OverviewDashboardViewProps) {
  const totalModels = state.models.length;
  const currentlyTraining = state.trainingRuns.filter((r) => r.status === 'running').length;
  const completedRuns = state.trainingRuns.filter((r) => r.status === 'completed').length;
  const datasetCount = state.datasets.length;
  const totalEpochs = state.models.reduce((sum, m) => sum + m.epochsCompleted, 0);

  const latestRun = state.trainingRuns[0] ?? null;
  const latestEvalItems = state.evaluations.slice(0, 5).map((e) => ({
    label: e.modelName,
    value: e.perplexity,
    unit: 'perplexity',
  }));

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
            Overview Dashboard
          </h1>
          <p className="mt-1 text-sm text-[#A7B0BB]">
            Live summary of your models, datasets, active training runs, and system resources.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('datasets')}
            className="whitespace-nowrap rounded-lg border border-[#26343C] bg-[#111820] px-4 py-2 text-sm font-medium text-[#F1F5F9] transition-colors hover:border-[#268BFF]"
          >
            Add Dataset
          </button>
          <button
            type="button"
            onClick={() => onNavigate('wizard')}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#16C784] px-4 py-2 text-sm font-semibold text-[#080B0F] transition-colors hover:bg-[#19dc92]"
          >
            Create Model
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Real KPI Row */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-4">
          <div className="text-xs text-[#A7B0BB]">Total Models</div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
            {totalModels}
          </div>
        </div>
        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-4">
          <div className="text-xs text-[#A7B0BB]">Training Now</div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#16C784]">
            {currentlyTraining}
          </div>
        </div>
        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-4">
          <div className="text-xs text-[#A7B0BB]">Completed Runs</div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
            {completedRuns}
          </div>
        </div>
        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-4">
          <div className="text-xs text-[#A7B0BB]">Datasets</div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
            {datasetCount}
          </div>
        </div>
        <div className="rounded-xl border border-[#26343C] bg-[#111820] p-4">
          <div className="text-xs text-[#A7B0BB]">Total Rounds</div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#268BFF]">
            {totalEpochs}
          </div>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Latest Training Loss
              </h2>
              <p className="text-xs text-[#A7B0BB]">
                {latestRun
                  ? `${latestRun.modelName} · ${latestRun.status}`
                  : 'No training runs recorded yet'}
              </p>
            </div>
            {latestRun && (
              <button
                type="button"
                onClick={() => onNavigate('training')}
                className="text-xs font-medium text-[#16C784] hover:underline"
              >
                Open monitor
              </button>
            )}
          </div>
          <LossCurveChart metrics={latestRun?.metrics ?? []} />
        </section>

        <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Model Performance Check
              </h2>
              <p className="text-xs text-[#A7B0BB]">
                Measured validation perplexity across evaluated checkpoints
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="text-xs font-medium text-[#268BFF] hover:underline"
            >
              Run evaluation
            </button>
          </div>
          <BarMetricChart
            items={latestEvalItems}
            primaryLabel="Evaluated Models"
            emptyText="Run a model evaluation to compare checkpoint scores here."
          />
        </section>
      </div>

      {/* Bottom Split: Latest Models + Hardware & Logs */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="rounded-xl border border-[#26343C] bg-[#111820] p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Latest Model Activity
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('wizard')}
              className="text-xs font-medium text-[#16C784] hover:underline"
            >
              New model
            </button>
          </div>

          {state.models.length === 0 ? (
            <div className="rounded-lg border border-[#26343C] bg-[#080B0F] p-8 text-center">
              <p className="text-sm text-[#A7B0BB]">
                No models have been created yet. Start with the guided builder to train your first
                model on your own text.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('wizard')}
                className="mt-4 rounded-lg bg-[#16C784] px-4 py-2 text-xs font-semibold text-[#080B0F]"
              >
                Open Model Builder
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-[#26343C] text-xs text-[#A7B0BB]">
                    <th className="pb-2.5 font-medium">Model</th>
                    <th className="pb-2.5 font-medium">Type</th>
                    <th className="pb-2.5 font-medium">Status</th>
                    <th className="pb-2.5 text-right font-medium">Loss</th>
                    <th className="pb-2.5 text-right font-medium">Rounds</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#26343C]/60">
                  {state.models.slice(0, 6).map((m) => (
                    <tr key={m.id} className="hover:bg-[#080B0F]/50">
                      <td className="py-2.5 pr-3 font-medium text-[#F1F5F9]">
                        <div>{m.name}</div>
                        <div className="text-xs font-normal text-[#A7B0BB]">{m.datasetName}</div>
                      </td>
                      <td className="py-2.5 pr-3 text-xs text-[#A7B0BB]">{m.kind}</td>
                      <td className="py-2.5 pr-3 text-xs">
                        <span
                          className={
                            m.status === 'ready'
                              ? 'text-[#16C784]'
                              : m.status === 'training'
                                ? 'text-[#268BFF]'
                                : 'text-[#A7B0BB]'
                          }
                        >
                          {m.status}
                        </span>
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#F1F5F9]">
                        {m.finalLoss !== null ? m.finalLoss.toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs tabular-nums text-[#A7B0BB]">
                        {m.epochsCompleted}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="space-y-6 lg:col-span-5">
          {/* Hardware monitor */}
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
              Hardware Monitor
            </h2>
            <div className="mt-4 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[#A7B0BB]">Processor</span>
                <span className="max-w-[210px] truncate font-mono text-[#F1F5F9]">
                  {systemStatus?.cpuModel ?? 'Detecting...'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#A7B0BB]">CPU Load (1m)</span>
                <span className="font-mono tabular-nums text-[#F1F5F9]">
                  {systemStatus ? `${systemStatus.cpuLoad1m} / ${systemStatus.cpuCores} cores` : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#A7B0BB]">System Memory</span>
                <span className="font-mono tabular-nums text-[#F1F5F9]">
                  {systemStatus
                    ? `${systemStatus.memoryUsedMb.toLocaleString()} / ${systemStatus.memoryTotalMb.toLocaleString()} MB (${systemStatus.memoryUsagePct}%)`
                    : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#A7B0BB]">Runtime Engine</span>
                <span className="font-mono text-[#16C784]">CPU Active</span>
              </div>
            </div>
          </div>

          {/* Recent Logs */}
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                Recent System Logs
              </h2>
              <button
                type="button"
                onClick={() => onNavigate('experiments')}
                className="text-xs font-medium text-[#268BFF] hover:underline"
              >
                View all
              </button>
            </div>
            {state.logs.length === 0 ? (
              <p className="text-xs text-[#A7B0BB]">No activity logged yet.</p>
            ) : (
              <div className="space-y-2.5">
                {state.logs.slice(0, 5).map((log) => (
                  <div
                    key={log.id}
                    className="border-b border-[#26343C]/60 pb-2 text-xs last:border-b-0 last:pb-0"
                  >
                    <div className="flex items-center justify-between text-[#A7B0BB]">
                      <span>
                        {log.area} ·{' '}
                        <span
                          className={
                            log.level === 'success'
                              ? 'text-[#16C784]'
                              : log.level === 'error'
                                ? 'text-red-400'
                                : 'text-[#268BFF]'
                          }
                        >
                          {log.level}
                        </span>
                      </span>
                      <span className="font-mono tabular-nums">
                        {new Date(log.timestamp).toLocaleTimeString()}
                      </span>
                    </div>
                    <p className="mt-0.5 text-[#F1F5F9]">{log.message}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
