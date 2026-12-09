import { useState, type ReactNode } from 'react';
import {
  LayoutDashboard,
  Wand2,
  Database,
  Scissors,
  Activity,
  SlidersHorizontal,
  FileSearch,
  Image as ImageIcon,
  Gauge,
  Minimize2,
  Terminal,
  Rocket,
  ClipboardList,
  Settings,
  Menu,
  X,
  Plus,
} from 'lucide-react';
import { NexoraLogo } from './NexoraLogo';
import { NavSectionId } from '../types';

export interface NavItem {
  id: NavSectionId;
  label: string;
  group: 'Workspace' | 'Build & Train' | 'Knowledge & Media' | 'Test & Publish';
  icon: typeof LayoutDashboard;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview Dashboard', group: 'Workspace', icon: LayoutDashboard },
  { id: 'wizard', label: 'Model Creation Studio', group: 'Build & Train', icon: Wand2 },
  { id: 'datasets', label: 'Dataset Management', group: 'Build & Train', icon: Database },
  { id: 'tokenizer', label: 'Tokenizer Laboratory', group: 'Build & Train', icon: Scissors },
  { id: 'training', label: 'Model Training', group: 'Build & Train', icon: Activity },
  { id: 'fine-tuning', label: 'Fine-Tuning Studio', group: 'Build & Train', icon: SlidersHorizontal },
  { id: 'rag', label: 'RAG Development', group: 'Knowledge & Media', icon: FileSearch },
  { id: 'multimodal', label: 'Multimodal AI Studio', group: 'Knowledge & Media', icon: ImageIcon },
  { id: 'evaluation', label: 'Model Evaluation', group: 'Test & Publish', icon: Gauge },
  { id: 'optimization', label: 'Model Optimization', group: 'Test & Publish', icon: Minimize2 },
  { id: 'playground', label: 'API Playground', group: 'Test & Publish', icon: Terminal },
  { id: 'deployment', label: 'Model Deployment', group: 'Test & Publish', icon: Rocket },
  { id: 'experiments', label: 'Experiments and Logs', group: 'Workspace', icon: ClipboardList },
  { id: 'settings', label: 'Settings', group: 'Workspace', icon: Settings },
];

const GROUPS: NavItem['group'][] = [
  'Workspace',
  'Build & Train',
  'Knowledge & Media',
  'Test & Publish',
];

interface WorkspaceShellProps {
  activeSection: NavSectionId;
  onSelectSection: (id: NavSectionId) => void;
  onGoLanding: () => void;
  trainingNowCount: number;
  children: ReactNode;
}

export function WorkspaceShell({
  activeSection,
  onSelectSection,
  onGoLanding,
  trainingNowCount,
  children,
}: WorkspaceShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentNav = NAV_ITEMS.find((n) => n.id === activeSection) ?? NAV_ITEMS[0];

  const renderNavList = () => (
    <div className="space-y-6 px-3 py-4">
      {GROUPS.map((group) => {
        const items = NAV_ITEMS.filter((i) => i.group === group);
        return (
          <div key={group} className="space-y-1">
            <div className="px-3 pb-1 text-xs font-medium text-[#A7B0BB]">{group}</div>
            {items.map((item) => {
              const Icon = item.icon;
              const isActive = item.id === activeSection;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectSection(item.id);
                    setMobileOpen(false);
                  }}
                  className={`flex w-full items-center justify-between gap-2.5 rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                    isActive
                      ? 'bg-[#111820] font-medium text-[#16C784] ring-1 ring-[#26343C]'
                      : 'text-[#A7B0BB] hover:bg-[#111820]/60 hover:text-[#F1F5F9]'
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    <Icon className={`h-4 w-4 shrink-0 ${isActive ? 'text-[#16C784]' : 'text-[#A7B0BB]'}`} />
                    <span className="truncate">{item.label}</span>
                  </span>
                  {item.id === 'training' && trainingNowCount > 0 && (
                    <span className="shrink-0 font-mono text-xs tabular-nums text-[#268BFF]">
                      {trainingNowCount}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#080B0F] text-[#F1F5F9]">
      {/* Desktop Sidebar */}
      <aside className="hidden w-[264px] shrink-0 flex-col border-r border-[#26343C] bg-[#080B0F] lg:flex">
        <div className="flex h-16 items-center gap-2.5 border-b border-[#26343C] px-5">
          <button
            type="button"
            onClick={onGoLanding}
            className="flex items-center gap-2.5 text-left focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#16C784]"
          >
            <NexoraLogo size={26} />
            <span className="whitespace-nowrap font-['Plus_Jakarta_Sans'] text-base font-semibold tracking-tight text-[#F1F5F9]">
              Nexora AI Lab
            </span>
          </button>
        </div>
        <div className="flex-1 overflow-y-auto">{renderNavList()}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-72 max-w-[85vw] flex-col border-r border-[#26343C] bg-[#080B0F]">
            <div className="flex h-16 items-center justify-between border-b border-[#26343C] px-5">
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  onGoLanding();
                }}
                className="flex items-center gap-2.5"
              >
                <NexoraLogo size={26} />
                <span className="font-['Plus_Jakarta_Sans'] text-base font-semibold text-[#F1F5F9]">
                  Nexora AI Lab
                </span>
              </button>
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="rounded-lg p-1.5 text-[#A7B0BB] hover:bg-[#111820] hover:text-[#F1F5F9]"
                aria-label="Close navigation"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto">{renderNavList()}</div>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-[#26343C] bg-[#080B0F]/95 px-4 backdrop-blur-md sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-[#26343C] bg-[#111820] p-2 text-[#A7B0BB] hover:text-[#F1F5F9] lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex min-w-0 items-center gap-2 text-sm">
              <button
                type="button"
                onClick={onGoLanding}
                className="hidden shrink-0 text-[#A7B0BB] hover:text-[#F1F5F9] sm:inline"
              >
                Nexora AI Lab
              </button>
              <span className="hidden text-[#26343C] sm:inline">/</span>
              <span className="truncate font-['Plus_Jakarta_Sans'] font-semibold text-[#F1F5F9]">
                {currentNav.label}
              </span>
            </div>
          </div>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => onSelectSection('wizard')}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#16C784] px-3.5 py-2 text-xs font-semibold text-[#080B0F] transition-colors hover:bg-[#19dc92]"
            >
              <Plus className="h-3.5 w-3.5" />
              New Model
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1200px] flex-1 px-4 py-6 sm:px-6 lg:py-8">
          {children}
        </main>
      </div>
    </div>
  );
}
