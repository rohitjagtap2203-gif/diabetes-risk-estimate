import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  LineChart,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { api } from './api';
import PredictionForm from './components/PredictionForm';
import PerformanceDashboard from './components/PerformanceDashboard';
import DatasetDashboard from './components/DatasetDashboard';
import FeatureImportanceView from './components/FeatureImportanceView';
import { EmptyState, LoadingSkeleton, NoticeBanner } from './components/ui';

const TABS = [
  { id: 'predict', label: '5-Year Risk Estimate', icon: Activity },
  { id: 'performance', label: 'Model Performance', icon: LineChart },
  { id: 'dataset', label: 'Dataset Analytics', icon: Database },
  { id: 'importance', label: 'Feature Importance', icon: BarChart3 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('predict');
  const [metadata, setMetadata] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [stats, setStats] = useState(null);
  const [featureImportance, setFeatureImportance] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const tabRefs = useRef([]);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [metaRes, metricsRes, statsRes, fiRes] = await Promise.all([
        api.getMetadata(),
        api.getMetrics(),
        api.getDatasetStats(),
        api.getFeatureImportance(),
      ]);
      setMetadata(metaRes);
      setMetrics(metricsRes);
      setStats(statsRes);
      setFeatureImportance(fiRes);
    } catch (err) {
      setError(
        err.message ||
          'Could not connect to the FastAPI backend. Make sure uvicorn is running on port 8000.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const [metaRes, metricsRes, statsRes, fiRes] = await Promise.all([
          api.getMetadata(),
          api.getMetrics(),
          api.getDatasetStats(),
          api.getFeatureImportance(),
        ]);
        if (!active) return;
        setMetadata(metaRes);
        setMetrics(metricsRes);
        setStats(statsRes);
        setFeatureImportance(fiRes);
      } catch (err) {
        if (!active) return;
        setError(
          err.message ||
            'Could not connect to the FastAPI backend. Make sure uvicorn is running on port 8000.'
        );
      } finally {
        if (active) setLoading(false);
      }
    }
    init();
    return () => {
      active = false;
    };
  }, []);

  const handleTabKeyDown = (e, index) => {
    let nextIndex = null;
    if (e.key === 'ArrowRight') nextIndex = (index + 1) % TABS.length;
    else if (e.key === 'ArrowLeft') nextIndex = (index - 1 + TABS.length) % TABS.length;
    else if (e.key === 'Home') nextIndex = 0;
    else if (e.key === 'End') nextIndex = TABS.length - 1;

    if (nextIndex !== null) {
      e.preventDefault();
      setActiveTab(TABS[nextIndex].id);
      tabRefs.current[nextIndex]?.focus();
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-canvas text-ink">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-brand focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-white focus:shadow-lg"
      >
        Skip to main content
      </a>

      {/* Header & Navigation */}
      <header className="bg-surface border-b border-line sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-10 h-10 rounded-xl bg-brand text-white flex items-center justify-center shrink-0">
              <Activity className="w-5 h-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 className="text-base sm:text-lg font-semibold text-ink leading-tight tracking-tight">
                Diabetes 5-Year Risk Estimate
              </h1>
              <p className="text-xs text-ink-muted leading-snug">
                Educational ML App · NIDDK Pima Indians Diabetes Cohort
              </p>
            </div>
          </div>

          {metadata && (
            <div className="hidden sm:flex flex-col items-end text-right text-xs text-ink-muted">
              <span className="text-ink-secondary font-medium">
                {metadata.model_family === 'LogisticRegression'
                  ? 'Logistic Regression'
                  : metadata.model_family || metadata.model_name}
              </span>
              <span className="tabular-nums">
                Study threshold:{' '}
                <strong className="text-ink font-semibold">
                  {(metadata.threshold * 100).toFixed(1)}%
                </strong>{' '}
                (OOF max-F1)
              </span>
            </div>
          )}
        </div>

        {/* Accessible Tab Navigation */}
        <nav
          aria-label="Dashboard sections"
          className="max-w-7xl mx-auto px-2 sm:px-6 lg:px-8 border-t border-line/70 py-1.5 sm:py-0"
        >
          <div
            role="tablist"
            aria-label="Application views"
            className="grid grid-cols-2 gap-1.5 sm:flex sm:gap-1"
          >
            {TABS.map((tab, index) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  ref={(el) => {
                    tabRefs.current[index] = el;
                  }}
                  id={`tab-${tab.id}`}
                  role="tab"
                  type="button"
                  aria-selected={isActive}
                  aria-controls={`panel-${tab.id}`}
                  tabIndex={isActive ? 0 : -1}
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  className={`inline-flex items-center justify-start gap-1.5 sm:gap-2 px-2.5 sm:px-4 py-2 sm:py-3 min-h-[44px] rounded-lg sm:rounded-none text-left text-xs sm:text-sm leading-tight font-medium border sm:border-0 sm:border-b-2 transition cursor-pointer ${
                    isActive
                      ? 'border-brand text-brand bg-brand-soft/60 sm:bg-brand-soft/40'
                      : 'border-line sm:border-transparent text-ink-secondary hover:text-ink hover:bg-surface-subtle/60 sm:hover:border-line-strong'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" aria-hidden="true" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>
        </nav>
      </header>

      {/* Persistent Educational / Population / OGTT Disclaimer */}
      <div className="bg-surface-subtle border-b border-line">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-start gap-2.5 text-xs text-ink">
          <ShieldAlert className="w-4 h-4 text-brand shrink-0 mt-0.5" aria-hidden="true" />
          <p className="leading-relaxed">
            <strong className="font-semibold">
              Educational Risk Estimate — Not a Medical Diagnosis.
            </strong>{' '}
            Estimates reflect <strong className="font-semibold">diabetes onset within 5 years</strong>{' '}
            trained exclusively on{' '}
            <strong className="font-semibold">Pima Indian women aged 21+</strong> (NIDDK).{' '}
            <strong className="font-semibold">Glucose and Insulin are 2-hour OGTT values</strong>,
            not fasting values.
          </p>
        </div>
      </div>

      {/* Main Content */}
      <main
        id="main-content"
        className="max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8 flex-1"
      >
        {loading ? (
          <LoadingSkeleton />
        ) : error ? (
          <div className="max-w-xl mx-auto">
            <NoticeBanner variant="danger" title="Backend Connection Error">
              <p>{error}</p>
              <p className="mt-2.5">
                Start the backend from the project root with:{' '}
                <code className="bg-surface px-1.5 py-0.5 rounded border border-danger-border font-mono text-xs break-all">
                  uvicorn backend.main:app --reload --port 8000
                </code>
              </p>
              <button
                type="button"
                onClick={loadAll}
                className="mt-4 inline-flex items-center gap-2 rounded-xl bg-brand hover:bg-brand-hover text-white px-4 py-2.5 min-h-[44px] text-sm font-medium transition cursor-pointer"
              >
                <RefreshCw className="w-4 h-4" aria-hidden="true" />
                Retry connection
              </button>
            </NoticeBanner>
          </div>
        ) : (
          <div
            role="tabpanel"
            id={`panel-${activeTab}`}
            aria-labelledby={`tab-${activeTab}`}
            className="focus:outline-none"
          >
            {activeTab === 'predict' &&
              (metadata ? (
                <PredictionForm metadata={metadata} />
              ) : (
                <EmptyState
                  icon={Activity}
                  title="Model metadata unavailable"
                  description="Metadata could not be loaded from the backend. Retry to restore the prediction form."
                />
              ))}
            {activeTab === 'performance' &&
              (metrics ? (
                <PerformanceDashboard metrics={metrics} />
              ) : (
                <EmptyState
                  icon={LineChart}
                  title="Performance metrics unavailable"
                  description="Evaluation metrics could not be loaded from the backend."
                />
              ))}
            {activeTab === 'dataset' &&
              (stats ? (
                <DatasetDashboard stats={stats} />
              ) : (
                <EmptyState
                  icon={Database}
                  title="Dataset summary unavailable"
                  description="Dataset analytics could not be loaded from the backend."
                />
              ))}
            {activeTab === 'importance' &&
              (featureImportance ? (
                <FeatureImportanceView featureImportance={featureImportance} />
              ) : (
                <EmptyState
                  icon={BarChart3}
                  title="Feature importance unavailable"
                  description="Permutation importance scores could not be loaded from the backend."
                />
              ))}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-line bg-surface mt-auto">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 text-xs text-ink-muted flex flex-wrap justify-between gap-2 leading-relaxed">
          <span>
            Educational risk estimate tool based on the NIDDK Pima Indians Diabetes cohort.
          </span>
          <span>Always consult a qualified healthcare professional for medical advice.</span>
        </div>
      </footer>
    </div>
  );
}
