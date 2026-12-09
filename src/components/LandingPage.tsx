import { ArrowRight, Layers, FileSearch, Cpu } from 'lucide-react';
import { motion } from 'motion/react';
import { NexoraLogo } from './NexoraLogo';
import { ParticleField } from './ParticleField';
import { NavSectionId, SystemStatus } from '../types';

interface LandingPageProps {
  systemStatus: SystemStatus | null;
  onStartBuilding: (section?: NavSectionId) => void;
}

export function LandingPage({ systemStatus, onStartBuilding }: LandingPageProps) {
  return (
    <div className="min-h-screen bg-[#080B0F] text-[#F1F5F9]">
      {/* 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-[#26343C] bg-[#080B0F]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1280px] items-center justify-between gap-8 px-6 py-4">
          <button
            type="button"
            onClick={() => onStartBuilding('overview')}
            className="flex shrink-0 items-center gap-2.5 text-left focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#16C784]"
          >
            <NexoraLogo size={28} />
            <span className="whitespace-nowrap font-['Plus_Jakarta_Sans'] text-lg font-semibold tracking-tight text-[#F1F5F9]">
              Nexora AI Lab
            </span>
          </button>

          <nav className="hidden items-center gap-6 text-sm font-medium text-[#A7B0BB] md:flex">
            <a
              href="#capabilities"
              className="whitespace-nowrap shrink-0 transition-colors hover:text-[#F1F5F9]"
            >
              Capabilities
            </a>
            <button
              type="button"
              onClick={() => onStartBuilding('wizard')}
              className="whitespace-nowrap shrink-0 transition-colors hover:text-[#F1F5F9]"
            >
              Model Builder
            </button>
            <button
              type="button"
              onClick={() => onStartBuilding('rag')}
              className="whitespace-nowrap shrink-0 transition-colors hover:text-[#F1F5F9]"
            >
              Document Q&A
            </button>
            <button
              type="button"
              onClick={() => onStartBuilding('deployment')}
              className="whitespace-nowrap shrink-0 transition-colors hover:text-[#F1F5F9]"
            >
              Deploy API
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => onStartBuilding('wizard')}
              className="whitespace-nowrap shrink-0 rounded-lg bg-[#16C784] px-4 py-2 text-sm font-semibold text-[#080B0F] transition-colors hover:bg-[#19dc92] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#16C784]"
            >
              Start Building
            </button>
          </div>
        </div>
      </header>

      {/* Hero Section with Subtle Animated Particle Field */}
      <section className="relative overflow-hidden border-b border-[#26343C]">
        <ParticleField />
        <div className="relative mx-auto grid max-w-[1280px] gap-12 px-6 py-20 lg:grid-cols-12 lg:items-center lg:py-28">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6 lg:col-span-7"
          >
            <p className="text-sm font-medium text-[#16C784]">
              Local Language Model Studio · Built for Clarity
            </p>
            <h1 className="max-w-2xl text-balance font-['Plus_Jakarta_Sans'] text-4xl font-bold leading-tight tracking-tight text-[#F1F5F9] sm:text-5xl">
              Create, train, and publish your own language models in one clear workspace.
            </h1>
            <p className="max-w-xl text-base leading-relaxed text-[#A7B0BB]">
              Upload your own text or documents, train compact custom models directly on your
              machine, test answers with real citations, and launch local API endpoints without
              needing external cloud keys or complex setup.
            </p>
            <div className="flex flex-wrap items-center gap-4 pt-2">
              <button
                type="button"
                onClick={() => onStartBuilding('wizard')}
                className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-[#16C784] px-5 py-3 text-sm font-semibold text-[#080B0F] transition-colors hover:bg-[#19dc92] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#16C784]"
              >
                Start Building
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => onStartBuilding('overview')}
                className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg border border-[#26343C] bg-[#111820] px-5 py-3 text-sm font-medium text-[#F1F5F9] transition-colors hover:border-[#268BFF] hover:text-white"
              >
                Explore Models
              </button>
            </div>
          </motion.div>

          {/* Live System Status Panel (real data from /api/system/status) */}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
            className="rounded-xl border border-[#26343C] bg-[#111820] p-6 lg:col-span-5"
          >
            <div className="flex items-center justify-between border-b border-[#26343C] pb-4">
              <div>
                <h2 className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                  Live Workspace Status
                </h2>
                <p className="text-xs text-[#A7B0BB]">
                  {systemStatus ? systemStatus.platform : 'Connecting to server'}
                </p>
              </div>
              <span className="text-xs font-medium text-[#16C784]">
                {systemStatus ? 'Ready' : 'Checking'}
              </span>
            </div>

            <div className="mt-5 grid grid-cols-2 gap-4">
              <div className="rounded-lg bg-[#080B0F] p-3.5">
                <div className="text-xs text-[#A7B0BB]">Saved Models</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
                  {systemStatus ? systemStatus.counts.models : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B0F] p-3.5">
                <div className="text-xs text-[#A7B0BB]">Datasets</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
                  {systemStatus ? systemStatus.counts.datasets : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B0F] p-3.5">
                <div className="text-xs text-[#A7B0BB]">CPU Cores</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
                  {systemStatus ? systemStatus.cpuCores : '—'}
                </div>
              </div>
              <div className="rounded-lg bg-[#080B0F] p-3.5">
                <div className="text-xs text-[#A7B0BB]">Memory Usage</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F1F5F9]">
                  {systemStatus ? `${systemStatus.memoryUsagePct}%` : '—'}
                </div>
              </div>
            </div>

            <div className="mt-4 flex items-center justify-between border-t border-[#26343C] pt-4 text-xs text-[#A7B0BB]">
              <span className="truncate pr-3">
                {systemStatus ? systemStatus.cpuModel : 'Detecting processor...'}
              </span>
              <span className="shrink-0 font-mono tabular-nums text-[#F1F5F9]">
                {systemStatus ? `${systemStatus.counts.deployments} active APIs` : ''}
              </span>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Clean 3-Column Capabilities Overview */}
      <section id="capabilities" className="mx-auto max-w-[1280px] px-6 py-16">
        <div className="mb-10 max-w-xl space-y-2">
          <h2 className="font-['Plus_Jakarta_Sans'] text-2xl font-semibold text-[#F1F5F9]">
            Everything needed from raw text to a live API
          </h2>
          <p className="text-sm text-[#A7B0BB]">
            Every step runs cleanly in one place with straightforward controls and real measurements.
          </p>
        </div>

        <div className="grid gap-6 md:grid-cols-3">
          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-6">
            <Layers className="h-5 w-5 text-[#16C784]" />
            <h3 className="mt-4 font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Guided Model Builder
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-[#A7B0BB]">
              Follow a clear 10-step workflow to pick text data, train a custom model from scratch,
              watch live loss charts, and adapt it to new topics.
            </p>
            <button
              type="button"
              onClick={() => onStartBuilding('wizard')}
              className="mt-5 text-sm font-medium text-[#16C784] hover:underline"
            >
              Open builder
            </button>
          </div>

          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-6">
            <FileSearch className="h-5 w-5 text-[#268BFF]" />
            <h3 className="mt-4 font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Document Q&A Studio
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-[#A7B0BB]">
              Upload PDF, TXT, or CSV files to index searchable passages, ask questions in plain
              language, and verify every answer against exact source quotes.
            </p>
            <button
              type="button"
              onClick={() => onStartBuilding('rag')}
              className="mt-5 text-sm font-medium text-[#268BFF] hover:underline"
            >
              Open Document Q&A
            </button>
          </div>

          <div className="rounded-xl border border-[#26343C] bg-[#111820] p-6">
            <Cpu className="h-5 w-5 text-[#16C784]" />
            <h3 className="mt-4 font-['Plus_Jakarta_Sans'] text-lg font-semibold text-[#F1F5F9]">
              Check, Shrink & Publish
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-[#A7B0BB]">
              Measure response speed and accuracy, shrink saved models to use less memory, and
              publish ready-to-call local API endpoints.
            </p>
            <button
              type="button"
              onClick={() => onStartBuilding('deployment')}
              className="mt-5 text-sm font-medium text-[#16C784] hover:underline"
            >
              Open Deployment
            </button>
          </div>
        </div>
      </section>

      <footer className="border-t border-[#26343C] bg-[#080B0F]">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-4 px-6 py-6 text-xs text-[#A7B0BB]">
          <span>Nexora AI Lab · Local Language Model Engineering Workspace</span>
          <button
            type="button"
            onClick={() => onStartBuilding('settings')}
            className="hover:text-[#F1F5F9]"
          >
            Security & Credentials
          </button>
        </div>
      </footer>
    </div>
  );
}
