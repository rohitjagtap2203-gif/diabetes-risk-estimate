import React from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';
import { AlertTriangle, Award, Scale } from 'lucide-react';

function fmt(val, digits = 4) {
  return typeof val === 'number' ? val.toFixed(digits) : '—';
}

function ConfusionMatrixCard({ title, subtitle, matrix, accent = 'teal' }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp;
  const borderClass = accent === 'teal' ? 'border-teal-200' : 'border-slate-200';

  return (
    <div className={`bg-white rounded-2xl border ${borderClass} p-5 shadow-sm`}>
      <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
      <p className="text-xs text-slate-500 mb-4">{subtitle}</p>
      <div className="grid grid-cols-3 gap-2 text-center text-xs">
        <div />
        <div className="font-medium text-slate-500 py-1">Pred: 0</div>
        <div className="font-medium text-slate-500 py-1">Pred: 1</div>

        <div className="font-medium text-slate-500 flex items-center justify-end pr-2">True: 0</div>
        <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3">
          <div className="text-xl font-bold text-emerald-900 tabular-nums">{tn}</div>
          <div className="text-[10px] text-emerald-700">TN ({((tn / total) * 100).toFixed(1)}%)</div>
        </div>
        <div className="rounded-xl bg-amber-50 border border-amber-200 p-3">
          <div className="text-xl font-bold text-amber-900 tabular-nums">{fp}</div>
          <div className="text-[10px] text-amber-700">FP ({((fp / total) * 100).toFixed(1)}%)</div>
        </div>

        <div className="font-medium text-slate-500 flex items-center justify-end pr-2">True: 1</div>
        <div className="rounded-xl bg-rose-50 border border-rose-200 p-3">
          <div className="text-xl font-bold text-rose-900 tabular-nums">{fn}</div>
          <div className="text-[10px] text-rose-700">FN ({((fn / total) * 100).toFixed(1)}%)</div>
        </div>
        <div className="rounded-xl bg-teal-50 border border-teal-200 p-3">
          <div className="text-xl font-bold text-teal-900 tabular-nums">{tp}</div>
          <div className="text-[10px] text-teal-700">TP ({((tp / total) * 100).toFixed(1)}%)</div>
        </div>
      </div>
    </div>
  );
}

export default function PerformanceDashboard({ metrics }) {
  if (!metrics) return null;

  const amendment = metrics.post_test_amendment;
  const deployed = metrics.test_evaluation?.deployed_at_selected_threshold;
  const deployedAt05 = metrics.test_evaluation?.deployed_at_05;
  const baseline = metrics.test_evaluation?.baseline_at_05;
  const deployedCurves = metrics.test_evaluation?.deployed_curves;
  const baselineCurves = metrics.test_evaluation?.baseline_curves;
  const deployedOofCal = metrics.test_evaluation?.deployed_oof_calibration_curve;
  const origBalancedOofCal = metrics.phase2_original_test_evaluation?.winner_oof_calibration_curve;
  const cvTable = metrics.cv_comparison || [];
  const baselineCv = metrics.baseline_cv;

  // Build ROC chart data by merging step curves onto sorted FPR grid
  const buildCurvePoints = (curve) =>
    curve.fpr.map((x, i) => ({ fpr: x, tpr: curve.tpr[i] }));

  // Build calibration curve series for overlay
  const depTestCalPts = (deployedCurves?.calibration_curve?.prob_pred || []).map((p, i) => ({
    pred: Number(p.toFixed(3)),
    deployed_test: Number(deployedCurves.calibration_curve.prob_true[i].toFixed(3)),
  }));
  const depOofCalPts = (deployedOofCal?.prob_pred || []).map((p, i) => ({
    pred: Number(p.toFixed(3)),
    deployed_oof: Number(deployedOofCal.prob_true[i].toFixed(3)),
  }));
  const baseTestCalPts = (baselineCurves?.calibration_curve?.prob_pred || []).map((p, i) => ({
    pred: Number(p.toFixed(3)),
    baseline_test: Number(baselineCurves.calibration_curve.prob_true[i].toFixed(3)),
  }));
  const origBalOofPts = (origBalancedOofCal?.prob_pred || []).map((p, i) => ({
    pred: Number(p.toFixed(3)),
    phase2_balanced_oof: Number(origBalancedOofCal.prob_true[i].toFixed(3)),
  }));

  const metricRows = [
    { key: 'accuracy', label: 'Accuracy', lowerBetter: false },
    { key: 'precision', label: 'Precision (class 1)', lowerBetter: false },
    { key: 'recall', label: 'Recall / Sensitivity', lowerBetter: false },
    { key: 'f1', label: 'F1 Score (class 1)', lowerBetter: false },
    { key: 'roc_auc', label: 'ROC-AUC', lowerBetter: false },
    { key: 'brier_score', label: 'Brier Score ↓', lowerBetter: true },
  ];

  const baselineBetterMetrics = metricRows
    .filter((r) =>
      r.lowerBetter
        ? baseline[r.key] < deployed[r.key]
        : baseline[r.key] > deployed[r.key]
    )
    .map((r) => r.label);

  return (
    <div className="space-y-6">
      {/* Post-Test Amendment Notice */}
      {amendment?.amended && (
        <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 flex gap-3 text-sm text-amber-950">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-semibold">
              Post-Test Amendment Notice — Test Metrics Are Not Fully Untouched
            </p>
            <p className="text-xs leading-relaxed text-amber-900">
              {amendment.reason} <strong>{amendment.caveat}</strong> Original Phase 2 winner (
              <span className="font-mono">{amendment.previous_selected_model}</span>) remains preserved in{' '}
              <span className="font-mono">artifacts/metrics.json</span> and{' '}
              <span className="font-mono">artifacts/model_phase2_balanced.joblib</span>.
            </p>
          </div>
        </div>
      )}

      {/* Side-by-side Deployed vs Original Baseline Comparison */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100 flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
              <Scale className="w-5 h-5 text-teal-700" />
              Deployed Model vs Original 7-Feature RF Baseline (Same 20% Test Split, n={metrics.split.n_test})
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              95% bootstrap confidence intervals ({metrics.test_evaluation.bootstrap_iterations.toLocaleString()} resamples). Wide overlapping CIs reflect the small test size (n={metrics.split.n_test}).
            </p>
          </div>
          {baselineBetterMetrics.length > 0 && (
            <div className="text-xs bg-slate-100 border border-slate-200 rounded-xl px-3 py-2 text-slate-700 max-w-md">
              <strong>Where original baseline scores higher on this test split:</strong>{' '}
              {baselineBetterMetrics.join(', ')}.
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600 text-xs uppercase tracking-wider">
              <tr>
                <th className="px-5 py-3">Metric</th>
                <th className="px-5 py-3">
                  Deployed LR (8 feat, unweighted)
                  <span className="block font-normal normal-case text-[11px] text-slate-500">
                    OOF max-F1 thr = {fmt(deployed.threshold, 4)}
                  </span>
                </th>
                <th className="px-5 py-3">
                  Deployed LR @ thr = 0.50
                </th>
                <th className="px-5 py-3">
                  Original RF Baseline (7 feat, raw)
                  <span className="block font-normal normal-case text-[11px] text-slate-500">
                    thr = 0.5000 (no zero imputation)
                  </span>
                </th>
                <th className="px-5 py-3">Higher on Test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {metricRows.map((row) => {
                const dVal = deployed[row.key];
                const bVal = baseline[row.key];
                const d05Val = deployedAt05[row.key];
                const dCi = deployed.bootstrap_95_ci[row.key];
                const bCi = baseline.bootstrap_95_ci[row.key];
                const baseWins = row.lowerBetter ? bVal < dVal : bVal > dVal;
                const tie = Math.abs(bVal - dVal) < 1e-6;

                return (
                  <tr key={row.key} className="hover:bg-slate-50/70">
                    <td className="px-5 py-3 font-medium text-slate-800">{row.label}</td>
                    <td className="px-5 py-3">
                      <span className="font-semibold text-slate-900">{fmt(dVal)}</span>
                      <span className="block text-[11px] text-slate-500">
                        95% CI: {fmt(dCi.lower)}–{fmt(dCi.upper)}
                      </span>
                    </td>
                    <td className="px-5 py-3 text-slate-600">{fmt(d05Val)}</td>
                    <td className="px-5 py-3">
                      <span className="font-semibold text-slate-900">{fmt(bVal)}</span>
                      <span className="block text-[11px] text-slate-500">
                        95% CI: {fmt(bCi.lower)}–{fmt(bCi.upper)}
                      </span>
                    </td>
                    <td className="px-5 py-3">
                      {tie ? (
                        <span className="inline-block text-xs px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">
                          Tie
                        </span>
                      ) : baseWins ? (
                        <span className="inline-block text-xs font-medium px-2 py-0.5 rounded-full bg-amber-100 text-amber-800">
                          Original RF
                        </span>
                      ) : (
                        <span className="inline-block text-xs font-medium px-2 py-0.5 rounded-full bg-teal-100 text-teal-800">
                          Deployed LR
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrices */}
      <div className="grid gap-6 md:grid-cols-2">
        <ConfusionMatrixCard
          title="Deployed Model Confusion Matrix"
          subtitle={`LogisticRegression (8 feat, unweighted) @ thr=${fmt(deployed.threshold, 4)}`}
          matrix={deployed.confusion_matrix}
          accent="teal"
        />
        <ConfusionMatrixCard
          title="Original RF Baseline Confusion Matrix"
          subtitle="RandomForest (7 feat, raw zeros, random_state=5) @ thr=0.5000"
          matrix={baseline.confusion_matrix}
          accent="slate"
        />
      </div>

      {/* ROC & Calibration Curves */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* ROC Curve */}
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">ROC Curve (Held-Out Test Set, n={metrics.split.n_test})</h3>
          <p className="text-xs text-slate-500 mb-4">
            Deployed LR AUC = <strong>{fmt(deployed.roc_auc)}</strong> vs Original RF AUC = <strong>{fmt(baseline.roc_auc)}</strong>
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -8, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }}
                />
                <Tooltip formatter={(val) => Number(val).toFixed(3)} />
                <Legend wrapperStyle={{ fontSize: 11, paddingTop: 10 }} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="#94a3b8"
                  strokeDasharray="5 5"
                  label={{ value: 'Random', position: 'insideTopRight', fontSize: 10, fill: '#64748b' }}
                />
                <Line
                  data={buildCurvePoints(deployedCurves.roc_curve)}
                  type="stepAfter"
                  dataKey="tpr"
                  name="Deployed LR (8 feat, unweighted)"
                  stroke="#0f766e"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  data={buildCurvePoints(baselineCurves.roc_curve)}
                  type="stepAfter"
                  dataKey="tpr"
                  name="Original RF Baseline (7 feat, raw)"
                  stroke="#64748b"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Calibration Curve */}
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Calibration Curve (8 Quantile Bins)</h3>
          <p className="text-xs text-slate-500 mb-4">
            Compares mean predicted probability vs observed positive rate. Closer to diagonal = better calibration.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="pred"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -8, fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: 'Observed Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }}
                />
                <Tooltip formatter={(val) => Number(val).toFixed(3)} />
                <Legend wrapperStyle={{ fontSize: 11, paddingTop: 10 }} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="#94a3b8"
                  strokeDasharray="5 5"
                />
                <Line
                  data={depOofCalPts}
                  type="monotone"
                  dataKey="deployed_oof"
                  name="Deployed LR (CV OOF)"
                  stroke="#0f766e"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
                <Line
                  data={depTestCalPts}
                  type="monotone"
                  dataKey="deployed_test"
                  name="Deployed LR (Test)"
                  stroke="#0284c7"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
                <Line
                  data={baseTestCalPts}
                  type="monotone"
                  dataKey="baseline_test"
                  name="Original RF (Test)"
                  stroke="#64748b"
                  strokeWidth={1.5}
                  strokeDasharray="3 3"
                  dot={{ r: 2.5 }}
                />
                {origBalOofPts.length > 0 && (
                  <Line
                    data={origBalOofPts}
                    type="monotone"
                    dataKey="phase2_balanced_oof"
                    name="Phase 2 Balanced LR (OOF)"
                    stroke="#d97706"
                    strokeWidth={1.5}
                    strokeDasharray="5 3"
                    dot={{ r: 2.5 }}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[11px] text-slate-500 mt-2">{metrics.calibration_note}</p>
        </div>
      </div>

      {/* Full Nested CV Table */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Award className="w-4 h-4 text-teal-700" />
            Nested 5×3-Fold Cross-Validation Comparison (80% Training Set, n={metrics.split.n_train})
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            All 12 candidate pipelines + the original 7-feature RF baseline evaluated on the exact same 5 outer stratified folds.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider">
              <tr>
                <th className="px-4 py-2.5">Model Candidate</th>
                <th className="px-4 py-2.5 text-center">Feat</th>
                <th className="px-4 py-2.5 text-center">Class Weight</th>
                <th className="px-4 py-2.5 text-right">CV ROC-AUC (Mean ± SD)</th>
                <th className="px-4 py-2.5 text-right">CV Brier ↓</th>
                <th className="px-4 py-2.5 text-right">CV F1 @ 0.5</th>
                <th className="px-4 py-2.5 text-right">CV Acc @ 0.5</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {cvTable.map((row) => {
                const isDeployed = row.name === metrics.deployed_model_summary?.model_name;
                const isOrigPick = row.name === metrics.selection?.selected_model;
                return (
                  <tr
                    key={row.name}
                    className={
                      isDeployed
                        ? 'bg-teal-50/70 font-medium'
                        : isOrigPick
                          ? 'bg-amber-50/40'
                          : 'hover:bg-slate-50'
                    }
                  >
                    <td className="px-4 py-2.5 font-mono text-[11px] text-slate-800">
                      {row.name}
                      {isDeployed && (
                        <span className="ml-2 inline-block font-sans text-[10px] font-semibold px-1.5 py-0.5 rounded bg-teal-700 text-white">
                          Deployed
                        </span>
                      )}
                      {isOrigPick && !isDeployed && (
                        <span className="ml-2 inline-block font-sans text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-200 text-amber-900">
                          Original Phase 2 Pick
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-center">{row.n_features}</td>
                    <td className="px-4 py-2.5 text-center">{row.class_weight}</td>
                    <td className="px-4 py-2.5 text-right">
                      {fmt(row.cv_roc_auc_mean)} ± {fmt(row.cv_roc_auc_std)}
                    </td>
                    <td className="px-4 py-2.5 text-right">{fmt(row.cv_brier_mean)}</td>
                    <td className="px-4 py-2.5 text-right">{fmt(row.cv_f1_at_05_mean)}</td>
                    <td className="px-4 py-2.5 text-right">{fmt(row.cv_accuracy_at_05_mean)}</td>
                  </tr>
                );
              })}
              {baselineCv && (
                <tr className="bg-slate-50/90 text-slate-700 italic">
                  <td className="px-4 py-2.5 font-mono text-[11px]">
                    {baselineCv.name}
                    <span className="ml-2 inline-block not-italic font-sans text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-200 text-slate-700">
                      Original Baseline
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-center">{baselineCv.n_features}</td>
                  <td className="px-4 py-2.5 text-center">{baselineCv.class_weight}</td>
                  <td className="px-4 py-2.5 text-right">
                    {fmt(baselineCv.cv_roc_auc_mean)} ± {fmt(baselineCv.cv_roc_auc_std)}
                  </td>
                  <td className="px-4 py-2.5 text-right">{fmt(baselineCv.cv_brier_mean)}</td>
                  <td className="px-4 py-2.5 text-right">{fmt(baselineCv.cv_f1_at_05_mean)}</td>
                  <td className="px-4 py-2.5 text-right">{fmt(baselineCv.cv_accuracy_at_05_mean)}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
