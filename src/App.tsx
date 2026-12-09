import { useCallback, useEffect, useState } from 'react';
import { AppStateSnapshot, NavSectionId, SystemStatus } from './types';
import { LandingPage } from './components/LandingPage';
import { WorkspaceShell } from './components/WorkspaceShell';
import { OverviewDashboardView } from './views/OverviewDashboardView';
import { ModelCreationWizardView } from './views/ModelCreationWizardView';
import { DatasetsView } from './views/DatasetsView';
import { TokenizerLabView } from './views/TokenizerLabView';
import { TrainingView } from './views/TrainingView';
import { FineTuningView } from './views/FineTuningView';
import { RagStudioView } from './views/RagStudioView';
import { MultimodalStudioView } from './views/MultimodalStudioView';
import { EvaluationView } from './views/EvaluationView';
import { OptimizationView } from './views/OptimizationView';
import { ApiPlaygroundView } from './views/ApiPlaygroundView';
import { DeploymentView } from './views/DeploymentView';
import { ExperimentsLogsView } from './views/ExperimentsLogsView';
import { SettingsView } from './views/SettingsView';

const EMPTY_STATE: AppStateSnapshot = {
  datasets: [],
  models: [],
  trainingRuns: [],
  evaluations: [],
  optimizations: [],
  ragCollections: [],
  deployments: [],
  multimodalAssets: [],
  logs: [],
  credentials: [],
};

export default function App() {
  const [showLanding, setShowLanding] = useState(true);
  const [activeSection, setActiveSection] = useState<NavSectionId>('overview');
  const [state, setState] = useState<AppStateSnapshot>(EMPTY_STATE);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [stateRes, sysRes] = await Promise.all([
        fetch('/api/state'),
        fetch('/api/system/status'),
      ]);
      if (stateRes.ok) {
        const nextState = (await stateRes.json()) as AppStateSnapshot;
        setState(nextState);
      }
      if (sysRes.ok) {
        const nextSys = (await sysRes.json()) as SystemStatus;
        setSystemStatus(nextSys);
      }
    } catch {
      // Silent retry on next poll interval
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  // Poll faster while a training run is active so live loss charts stream smoothly
  const hasRunningJob = state.trainingRuns.some((r) => r.status === 'running');
  useEffect(() => {
    const intervalMs = hasRunningJob ? 900 : 8000;
    const timer = window.setInterval(() => {
      void refreshAll();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [hasRunningJob, refreshAll]);

  if (showLanding) {
    return (
      <LandingPage
        systemStatus={systemStatus}
        onStartBuilding={(section) => {
          setActiveSection(section ?? 'overview');
          setShowLanding(false);
        }}
      />
    );
  }

  const trainingNowCount = state.trainingRuns.filter((r) => r.status === 'running').length;

  return (
    <WorkspaceShell
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      onGoLanding={() => setShowLanding(true)}
      trainingNowCount={trainingNowCount}
    >
      {activeSection === 'overview' && (
        <OverviewDashboardView
          state={state}
          systemStatus={systemStatus}
          onNavigate={setActiveSection}
        />
      )}
      {activeSection === 'wizard' && (
        <ModelCreationWizardView
          state={state}
          onRefresh={refreshAll}
          onNavigate={setActiveSection}
        />
      )}
      {activeSection === 'datasets' && (
        <DatasetsView datasets={state.datasets} onRefresh={refreshAll} />
      )}
      {activeSection === 'tokenizer' && <TokenizerLabView datasets={state.datasets} />}
      {activeSection === 'training' && <TrainingView state={state} onRefresh={refreshAll} />}
      {activeSection === 'fine-tuning' && <FineTuningView state={state} onRefresh={refreshAll} />}
      {activeSection === 'rag' && (
        <RagStudioView collections={state.ragCollections} onRefresh={refreshAll} />
      )}
      {activeSection === 'multimodal' && (
        <MultimodalStudioView state={state} onRefresh={refreshAll} />
      )}
      {activeSection === 'evaluation' && <EvaluationView state={state} onRefresh={refreshAll} />}
      {activeSection === 'optimization' && (
        <OptimizationView state={state} onRefresh={refreshAll} />
      )}
      {activeSection === 'playground' && <ApiPlaygroundView state={state} onRefresh={refreshAll} />}
      {activeSection === 'deployment' && <DeploymentView state={state} onRefresh={refreshAll} />}
      {activeSection === 'experiments' && <ExperimentsLogsView state={state} />}
      {activeSection === 'settings' && (
        <SettingsView
          credentials={state.credentials}
          systemStatus={systemStatus}
          onRefresh={refreshAll}
        />
      )}
    </WorkspaceShell>
  );
}
