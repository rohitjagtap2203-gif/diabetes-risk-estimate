import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  LineChart,
  ShieldAlert,
  Loader2,
  AlertCircle,
} from 'lucide-react';
import { api } from './api';
import PredictionForm from './components/PredictionForm';
import PerformanceDashboard from './components/PerformanceDashboard';
import DatasetDashboard from './components/DatasetDashboard';
import FeatureImportanceView from './components/FeatureImportanceView';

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

  useEffect(() => {
    let active = true;
    async function loadAll() {
      setLoading(true);
      setError(null);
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
    loadAll();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-700 text-white flex items-center justify-center shadow-sm">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900 leading-tight">
                Diabetes 5-Year Risk Estimate
              </h1>
              <p className="text-xs text-slate-500">
                Educational ML Application • NIDDK Pima Indians Diabetes Cohort
              </p>
            </div>
          </div>

          {metadata && (
            <div className="text-right text-xs text-slate-500 hidden sm:block">
              <div className="font-mono text-slate-700 font-medium">{metadata.model_name}</div>
              <div>
                OOF max-F1 threshold: <strong className="tabular-nums">{(metadata.threshold * 100).toFixed(1)}%</strong>
              </div>
            </div>
          )}
        </div>

        {/* Navigation Tabs */}
        <nav className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex gap-1 overflow-x-auto">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition whitespace-nowrap cursor-pointer ${
                  isActive
                    ? 'border-teal-700 text-teal-800'
                    : 'border-transparent text-slate-500 hover:text-slate-800 hover:border-slate-300'
                }`}
              >
                <Icon className="w-4 h-4" />
                {tab.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Persistent Educational / Population Disclaimer Banner */}
      <div className="bg-slate-900 text-slate-100">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-start sm:items-center gap-2.5 text-xs">
          <ShieldAlert className="w-4 h-4 text-teal-400 shrink-0 mt-0.5 sm:mt-0" />
          <p className="leading-relaxed">
            <strong>Educational Risk Estimate — Not a Medical Diagnosis.</strong> Estimates reflect{' '}
            <strong>diabetes onset within 5 years</strong> trained exclusively on{' '}
            <strong>Pima Indian women aged 21+</strong> (NIDDK).{' '}
            <strong>Glucose and Insulin are 2-hour OGTT values</strong>, not fasting values.
          </p>
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 flex-1">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-24 text-slate-500">
            <Loader2 className="w-8 h-8 animate-spin text-teal-700 mb-3" />
            <p className="text-sm font-medium">Loading model artifacts from FastAPI backend…</p>
          </div>
        ) : error ? (
          <div className="max-w-xl mx-auto rounded-2xl border border-rose-200 bg-rose-50 p-6 text-rose-900">
            <div className="flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <h2 className="text-sm font-semibold">Backend Connection Error</h2>
                <p className="text-xs mt-1">{error}</p>
                <p className="text-xs mt-3 text-rose-800">
                  Start the backend from the project root with:{' '}
                  <code className="bg-white/80 px-1.5 py-0.5 rounded font-mono">
                    uvicorn backend.main:app --reload --port 8000
                  </code>
                </p>
              </div>
            </div>
          </div>
        ) : (
          <>
            {activeTab === 'predict' && <PredictionForm metadata={metadata} />}
            {activeTab === 'performance' && <PerformanceDashboard metrics={metrics} />}
            {activeTab === 'dataset' && <DatasetDashboard stats={stats} />}
            {activeTab === 'importance' && (
              <FeatureImportanceView featureImportance={featureImportance} />
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white mt-auto">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 text-xs text-slate-500 flex flex-wrap justify-between gap-2">
          <span>
            Educational ML project • Original <code className="font-mono">app.py</code> &amp;{' '}
            <code className="font-mono">diabetes.csv</code> preserved unchanged.
          </span>
          <span>Always consult a qualified healthcare professional for medical advice.</span>
        </div>
      </footer>
    </div>
  );
}
