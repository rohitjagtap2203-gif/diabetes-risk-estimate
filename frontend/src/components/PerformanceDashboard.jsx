import React from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award, Scale } from 'lucide-react';
import { Card, ChartCard, ChartTooltip, KpiCard, NoticeBanner } from './ui';

function fmt(val, digits = 4) {
  return typeof val === 'number' ? val.toFixed(digits) : '—';
}

function ConfusionMatrixCard({ title, subtitle, matrix, accent = 'brand' }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp;
  const borderClass = accent === 'brand' ? 'border-brand-border' : 'border-line';

  return (
    <Card className={`p-4 sm:p-5 border ${borderClass} min-w-0`}>
      <h3 className="text-[15px] font-semibold text-ink">{title}</h3>
      <p className="text-xs text-ink-muted mt-0.5 mb-4">{subtitle}</p>
      <div className="overflow-x-auto">
        <div className="grid grid-cols-3 gap-2 text-center text-xs min-w-[260px]">
          <div />
          <div className="font-medium text-ink-secondary py-1 leading-tight">
            Predicted: Lower (0)
          </div>
          <div className="font-medium text-ink-secondary py-1 leading-tight">
            Predicted: Elevated (1)
          </div>

          <div className="font-medium text-ink-secondary flex items-center justify-end pr-1.5 text-right leading-tight">
            Observed: No onset (0)
          </div>
          <div className="rounded-xl bg-lower-bg border border-lower-border p-3">
            <div className="text-xl font-semibold text-lower-text tabular-nums">{tn}</div>
            <div className="text-xs text-ink-secondary tabular-nums">
              TN ({((tn / total) * 100).toFixed(1)}%)
            </div>
          </div>
          <div className="rounded-xl bg-warn-bg border border-warn-border p-3">
            <div className="text-xl font-semibold text-warn-text tabular-nums">{fp}</div>
            <div className="text-xs text-ink-secondary tabular-nums">
              FP ({((fp / total) * 100).toFixed(1)}%)
            </div>
          </div>

          <div className="font-medium text-ink-secondary flex items-center justify-end pr-1.5 text-right leading-tight">
            Observed: 5-yr onset (1)
          </div>
          <div className="rounded-xl bg-elevated-bg border border-elevated-border p-3">
            <div className="text-xl font-semibold text-elevated-text tabular-nums">{fn}</div>
            <div className="text-xs text-ink-secondary tabular-nums">
              FN ({((fn / total) * 100).toFixed(1)}%)
            </div>
          </div>
          <div className="rounded-xl bg-brand-soft border border-brand-border p-3">
            <div className="text-xl font-semibold text-brand tabular-nums">{tp}</div>
            <div className="text-xs text-ink-secondary tabular-nums">
              TP ({((tp / total) * 100).toFixed(1)}%)
            </div>
          </div>
        </div>
      </div>
    </Card>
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

  const buildCurvePoints = (curve) =>
    (curve?.fpr || []).map((x, i) => ({ fpr: x, tpr: curve.tpr[i] }));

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
      <div>
        <h2 className="text-xl font-semibold text-ink tracking-tight">Model Performance</h2>
        <p className="text-sm text-ink-secondary mt-1">
          Held-out test metrics and nested cross-validation comparisons across candidate pipelines.
        </p>
      </div>

      {/* Post-Test Amendment Notice */}
      {amendment?.amended && (
        <NoticeBanner
          variant="warning"
          title="Post-Test Amendment Notice — Test Metrics Are Not Fully Untouched"
        >
          <p className="[overflow-wrap:anywhere]">
            {amendment.reason} <strong>{amendment.caveat}</strong> Original Phase 2 winner (
            <span className="font-mono break-all">{amendment.previous_selected_model}</span>)
            remains preserved in <span className="font-mono break-all">artifacts/metrics.json</span>{' '}
            and{' '}
            <span className="font-mono break-all">artifacts/model_phase2_balanced.joblib</span>.
          </p>
        </NoticeBanner>
      )}

      {/* Key Numbers Summary */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Deployed Test ROC-AUC"
          value={fmt(deployed?.roc_auc, 3)}
          subtext={
            deployed?.bootstrap_95_ci?.roc_auc
              ? `95% CI: ${fmt(deployed.bootstrap_95_ci.roc_auc.lower, 3)}–${fmt(deployed.bootstrap_95_ci.roc_auc.upper, 3)}`
              : 'Higher indicates stronger ranking'
          }
          accent="brand"
        />
        <KpiCard
          label="Deployed Test F1"
          value={fmt(deployed?.f1, 3)}
          subtext={`At ${(deployed.threshold * 100).toFixed(1)}% OOF max-F1 threshold`}
        />
        <KpiCard
          label="Deployed Brier Score"
          value={fmt(deployed?.brier_score, 3)}
          subtext="Lower indicates better-calibrated probabilities"
        />
        <KpiCard
          label="Evaluation Split"
          value={`n = ${metrics.split.n_test}`}
          subtext={`${metrics.split.n_train} train rows · ${metrics.split.outer_cv_folds}×${metrics.split.inner_cv_folds} nested CV`}
        />
      </div>

      {/* Side-by-side Deployed vs Original Baseline Comparison */}
      <Card className="overflow-hidden">
        <div className="p-4 sm:p-5 border-b border-line flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-[15px] font-semibold text-ink flex items-center gap-2">
              <Scale className="w-4 h-4 text-brand shrink-0" aria-hidden="true" />
              <span>
                Deployed Model vs Original 7-Feature RF Baseline (n={metrics.split.n_test})
              </span>
            </h3>
            <p className="text-xs text-ink-muted mt-1 leading-relaxed">
              95% bootstrap confidence intervals (
              {metrics.test_evaluation.bootstrap_iterations.toLocaleString()} resamples). Wide
              overlapping CIs reflect the small test size (n={metrics.split.n_test}).
            </p>
          </div>
          {baselineBetterMetrics.length > 0 && (
            <div className="text-xs bg-surface-subtle border border-line rounded-xl px-3 py-2 text-ink-secondary max-w-md leading-relaxed">
              <strong className="text-ink">Where original baseline scores higher:</strong>{' '}
              {baselineBetterMetrics.join(', ')}.
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left min-w-[680px]">
            <thead className="bg-surface-subtle text-ink-secondary text-xs uppercase tracking-wider">
              <tr>
                <th scope="col" className="px-4 sm:px-5 py-3">Metric</th>
                <th scope="col" className="px-4 sm:px-5 py-3">
                  Deployed LR (8 feat)
                  <span className="block font-normal normal-case text-xs text-ink-muted">
                    thr = {fmt(deployed.threshold, 4)}
                  </span>
                </th>
                <th scope="col" className="px-4 sm:px-5 py-3">Deployed LR @ 0.50</th>
                <th scope="col" className="px-4 sm:px-5 py-3">
                  Original RF Baseline (7 feat)
                  <span className="block font-normal normal-case text-xs text-ink-muted">
                    thr = 0.5000 (raw zeros)
                  </span>
                </th>
                <th scope="col" className="px-4 sm:px-5 py-3">Higher on Test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/80 tabular-nums">
              {metricRows.map((row) => {
                const dVal = deployed[row.key];
                const bVal = baseline[row.key];
                const d05Val = deployedAt05[row.key];
                const dCi = deployed.bootstrap_95_ci[row.key];
                const bCi = baseline.bootstrap_95_ci[row.key];
                const baseWins = row.lowerBetter ? bVal < dVal : bVal > dVal;
                const tie = Math.abs(bVal - dVal) < 1e-6;

                return (
                  <tr key={row.key} className="hover:bg-surface-subtle/50">
                    <td className="px-4 sm:px-5 py-3 font-medium text-ink">{row.label}</td>
                    <td className="px-4 sm:px-5 py-3">
                      <span className="font-semibold text-ink">{fmt(dVal)}</span>
                      <span className="block text-xs text-ink-muted">
                        95% CI: {fmt(dCi.lower)}–{fmt(dCi.upper)}
                      </span>
                    </td>
                    <td className="px-4 sm:px-5 py-3 text-ink-secondary">{fmt(d05Val)}</td>
                    <td className="px-4 sm:px-5 py-3">
                      <span className="font-semibold text-ink">{fmt(bVal)}</span>
                      <span className="block text-xs text-ink-muted">
                        95% CI: {fmt(bCi.lower)}–{fmt(bCi.upper)}
                      </span>
                    </td>
                    <td className="px-4 sm:px-5 py-3">
                      {tie ? (
                        <span className="inline-block text-xs font-medium px-2.5 py-0.5 rounded-full bg-surface-subtle text-ink-secondary">
                          Tie
                        </span>
                      ) : baseWins ? (
                        <span className="inline-block text-xs font-medium px-2.5 py-0.5 rounded-full bg-warn-bg border border-warn-border text-warn-text">
                          Original RF
                        </span>
                      ) : (
                        <span className="inline-block text-xs font-medium px-2.5 py-0.5 rounded-full bg-brand-soft border border-brand-border text-brand">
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
      </Card>

      {/* Confusion Matrices */}
      <div className="space-y-3">
        <div className="grid gap-5 md:grid-cols-2">
          <ConfusionMatrixCard
            title="Deployed Model Confusion Matrix"
            subtitle={`LogisticRegression (8 feat, unweighted) @ thr=${fmt(deployed.threshold, 4)}`}
            matrix={deployed.confusion_matrix}
            accent="brand"
          />
          <ConfusionMatrixCard
            title="Original RF Baseline Confusion Matrix"
            subtitle="RandomForest (7 feat, raw zeros, random_state=5) @ thr=0.5000"
            matrix={baseline.confusion_matrix}
            accent="baseline"
          />
        </div>
        <p className="text-xs text-ink-secondary px-1">
          Each grid compares predicted risk groups against observed 5-year study outcomes; false
          negatives (FN) show observed 5-year onset cases that received a lower estimate.
        </p>
      </div>

      {/* ROC & Calibration Curves */}
      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard
          title={`ROC Curve (Held-Out Test Set, n=${metrics.split.n_test})`}
          subtitle={`Deployed LR AUC = ${fmt(deployed.roc_auc)} · Original RF AUC = ${fmt(baseline.roc_auc)}`}
          explanation="A curve closer to the top-left corner separates observed 5-year onset cases from non-onset cases more effectively than random guessing (dashed diagonal)."
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 16, left: 6, bottom: 22 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  tick={{ fontSize: 12, fill: '#445553' }}
                  label={{
                    value: 'False Positive Rate',
                    position: 'insideBottom',
                    offset: -12,
                    fontSize: 12,
                    fill: '#445553',
                    style: { textAnchor: 'middle' },
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  width={52}
                  tickFormatter={(v) => v.toFixed(1)}
                  tick={{ fontSize: 12, fill: '#445553' }}
                  label={{
                    value: 'True Positive Rate',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 10,
                    fontSize: 12,
                    fill: '#445553',
                    style: { textAnchor: 'middle' },
                  }}
                />
                <Tooltip
                  content={
                    <ChartTooltip
                      labelFormatter={(label) =>
                        typeof label === 'number'
                          ? `False Positive Rate: ${label.toFixed(3)}`
                          : ''
                      }
                      valueFormatter={(val, name) => [
                        `${Number(val).toFixed(3)} TPR`,
                        name,
                      ]}
                    />
                  }
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 14 }} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="#94A3B8"
                  strokeDasharray="5 5"
                />
                <Line
                  data={buildCurvePoints(deployedCurves.roc_curve)}
                  type="stepAfter"
                  dataKey="tpr"
                  name="Deployed LR (8 feat)"
                  stroke="#0F6B66"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  data={buildCurvePoints(baselineCurves.roc_curve)}
                  type="stepAfter"
                  dataKey="tpr"
                  name="Original RF (7 feat)"
                  stroke="#64748B"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Calibration Curve (8 Quantile Bins)"
          subtitle="Mean predicted probability compared with observed 5-year onset rate."
          explanation="Points closer to the dashed diagonal mean the model's stated probabilities match the rates actually observed in each group."
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 16, left: 6, bottom: 22 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" />
                <XAxis
                  type="number"
                  dataKey="pred"
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  tick={{ fontSize: 12, fill: '#445553' }}
                  label={{
                    value: 'Mean Predicted Probability',
                    position: 'insideBottom',
                    offset: -12,
                    fontSize: 12,
                    fill: '#445553',
                    style: { textAnchor: 'middle' },
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  width={52}
                  tickFormatter={(v) => v.toFixed(1)}
                  tick={{ fontSize: 12, fill: '#445553' }}
                  label={{
                    value: 'Observed Positive Rate',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 10,
                    fontSize: 12,
                    fill: '#445553',
                    style: { textAnchor: 'middle' },
                  }}
                />
                <Tooltip
                  content={
                    <ChartTooltip
                      labelFormatter={(label) =>
                        typeof label === 'number'
                          ? `Predicted probability: ${(label * 100).toFixed(1)}%`
                          : ''
                      }
                      valueFormatter={(val, name) => [
                        `${(Number(val) * 100).toFixed(1)}% observed`,
                        name,
                      ]}
                    />
                  }
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 14 }} />
                <ReferenceLine
                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                  stroke="#94A3B8"
                  strokeDasharray="5 5"
                />
                <Line
                  data={depOofCalPts}
                  type="monotone"
                  dataKey="deployed_oof"
                  name="Deployed LR (CV OOF)"
                  stroke="#0F6B66"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
                <Line
                  data={depTestCalPts}
                  type="monotone"
                  dataKey="deployed_test"
                  name="Deployed LR (Test)"
                  stroke="#0284C7"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
                <Line
                  data={baseTestCalPts}
                  type="monotone"
                  dataKey="baseline_test"
                  name="Original RF (Test)"
                  stroke="#64748B"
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
                    stroke="#B4690E"
                    strokeWidth={1.5}
                    strokeDasharray="5 3"
                    dot={{ r: 2.5 }}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
          {metrics.calibration_note && (
            <p className="text-xs text-ink-muted mt-2 leading-relaxed">
              {metrics.calibration_note}
            </p>
          )}
        </ChartCard>
      </div>

      {/* Full Nested CV Table */}
      <Card className="overflow-hidden">
        <div className="p-4 sm:p-5 border-b border-line">
          <h3 className="text-[15px] font-semibold text-ink flex items-center gap-2">
            <Award className="w-4 h-4 text-brand shrink-0" aria-hidden="true" />
            <span>
              Nested {metrics.split.outer_cv_folds}×{metrics.split.inner_cv_folds}-Fold
              Cross-Validation Comparison (n={metrics.split.n_train})
            </span>
          </h3>
          <p className="text-xs text-ink-muted mt-1 leading-relaxed">
            Candidate pipelines and the original 7-feature RF baseline evaluated on the exact same
            outer stratified folds.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left min-w-[760px]">
            <thead className="bg-surface-subtle text-ink-secondary uppercase tracking-wider">
              <tr>
                <th scope="col" className="px-4 py-3">Model Candidate</th>
                <th scope="col" className="px-4 py-3 text-center">Feat</th>
                <th scope="col" className="px-4 py-3 text-center">Class Weight</th>
                <th scope="col" className="px-4 py-3 text-right">CV ROC-AUC (Mean ± SD)</th>
                <th scope="col" className="px-4 py-3 text-right">CV Brier ↓</th>
                <th scope="col" className="px-4 py-3 text-right">CV F1 @ 0.5</th>
                <th scope="col" className="px-4 py-3 text-right">CV Acc @ 0.5</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/80 tabular-nums">
              {cvTable.map((row) => {
                const isDeployed = row.name === metrics.deployed_model_summary?.model_name;
                const isOrigPick = row.name === metrics.selection?.selected_model;
                return (
                  <tr
                    key={row.name}
                    className={
                      isDeployed
                        ? 'bg-brand-soft/60 font-medium'
                        : isOrigPick
                          ? 'bg-warn-bg/60'
                          : 'hover:bg-surface-subtle/50'
                    }
                  >
                    <td className="px-4 py-3 font-mono text-ink">
                      {row.name}
                      {isDeployed && (
                        <span className="ml-2 inline-block font-sans text-xs font-semibold px-2 py-0.5 rounded-full bg-brand text-white">
                          Deployed
                        </span>
                      )}
                      {isOrigPick && !isDeployed && (
                        <span className="ml-2 inline-block font-sans text-xs font-medium px-2 py-0.5 rounded-full bg-warn-bg border border-warn-border text-warn-text">
                          Original Pick
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-center">{row.n_features}</td>
                    <td className="px-4 py-3 text-center">{row.class_weight}</td>
                    <td className="px-4 py-3 text-right">
                      {fmt(row.cv_roc_auc_mean)} ± {fmt(row.cv_roc_auc_std)}
                    </td>
                    <td className="px-4 py-3 text-right">{fmt(row.cv_brier_mean)}</td>
                    <td className="px-4 py-3 text-right">{fmt(row.cv_f1_at_05_mean)}</td>
                    <td className="px-4 py-3 text-right">{fmt(row.cv_accuracy_at_05_mean)}</td>
                  </tr>
                );
              })}
              {baselineCv && (
                <tr className="bg-surface-subtle/80 text-ink-secondary italic">
                  <td className="px-4 py-3 font-mono">
                    {baselineCv.name}
                    <span className="ml-2 inline-block not-italic font-sans text-xs font-medium px-2 py-0.5 rounded-full bg-line text-ink-secondary">
                      Original Baseline
                    </span>
                  </td>
                  <td className="px-4 py-3 text-center">{baselineCv.n_features}</td>
                  <td className="px-4 py-3 text-center">{baselineCv.class_weight}</td>
                  <td className="px-4 py-3 text-right">
                    {fmt(baselineCv.cv_roc_auc_mean)} ± {fmt(baselineCv.cv_roc_auc_std)}
                  </td>
                  <td className="px-4 py-3 text-right">{fmt(baselineCv.cv_brier_mean)}</td>
                  <td className="px-4 py-3 text-right">{fmt(baselineCv.cv_f1_at_05_mean)}</td>
                  <td className="px-4 py-3 text-right">{fmt(baselineCv.cv_accuracy_at_05_mean)}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
