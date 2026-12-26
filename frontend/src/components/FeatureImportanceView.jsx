import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Info } from 'lucide-react';
import { Card, ChartCard, ChartTooltip, KpiCard, NoticeBanner } from './ui';

const COMPACT_LABELS = {
  Glucose: 'Glucose (OGTT)',
  Pregnancies: 'Pregnancies',
  BMI: 'BMI',
  DiabetesPedigreeFunction: 'Pedigree (DPF)',
  Age: 'Age',
  BloodPressure: 'Blood Pressure',
  SkinThickness: 'Skin Thickness',
  Insulin: 'Insulin (OGTT)',
};

export default function FeatureImportanceView({ featureImportance }) {
  const [viewportWidth, setViewportWidth] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth : 1024
  );

  useEffect(() => {
    if (typeof window === 'undefined') return;
    let rafId = null;
    const onResize = () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        setViewportWidth(window.innerWidth);
      });
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, []);

  const isCompact = viewportWidth < 640;

  if (!featureImportance) return null;

  const items = featureImportance.importances || [];
  const top1 = items[0];
  const top2 = items[1];
  const top3 = items[2];

  const chartData = items.map((item) => ({
    ...item,
    displayLabel: isCompact ? COMPACT_LABELS[item.feature] || item.label : item.label,
  }));

  const isPostTest = /post-test amendment/i.test(featureImportance.evaluated_on || '');

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-ink tracking-tight">Feature Importance</h2>
        <p className="text-sm text-ink-secondary mt-1">
          Permutation importance measured as the mean drop in test ROC-AUC for{' '}
          <span className="font-mono text-ink">{featureImportance.model_name}</span>.
        </p>
      </div>

      {/* Key Numbers Summary */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="#1 Predictor"
          value={top1 ? `+${top1.importance_mean.toFixed(3)}` : '—'}
          subtext={top1 ? `${top1.label} (mean ROC-AUC drop)` : 'Unavailable'}
          accent="brand"
        />
        <KpiCard
          label="#2 Predictor"
          value={top2 ? `+${top2.importance_mean.toFixed(3)}` : '—'}
          subtext={top2 ? `${top2.label} (mean ROC-AUC drop)` : 'Unavailable'}
        />
        <KpiCard
          label="#3 Predictor"
          value={top3 ? `+${top3.importance_mean.toFixed(3)}` : '—'}
          subtext={top3 ? `${top3.label} (mean ROC-AUC drop)` : 'Unavailable'}
        />
        <KpiCard
          label="Permutations"
          value={`${featureImportance.n_repeats} repeats`}
          subtext="Shuffled per feature · ROC-AUC drop"
        />
      </div>

      {/* Evaluation / Amendment Note */}
      {featureImportance.evaluated_on && (
        <NoticeBanner
          variant={isPostTest ? 'warning' : 'neutral'}
          title="Evaluation Scope"
        >
          Evaluated on: <strong>{featureImportance.evaluated_on}</strong>
        </NoticeBanner>
      )}

      {/* Horizontal Bar Chart */}
      <ChartCard
        title="Permutation Feature Importance (Deployed Model)"
        subtitle={`Mean drop in ROC-AUC across ${featureImportance.n_repeats} random shuffles per feature.`}
        explanation="Longer bars indicate features whose values most strongly affect the model's ranking when shuffled; values near zero indicate little standalone impact on test ROC-AUC."
      >
        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              key={isCompact ? 'compact' : 'wide'}
              data={chartData}
              layout="vertical"
              margin={{
                top: 8,
                right: isCompact ? 16 : 32,
                left: isCompact ? 4 : 16,
                bottom: 22,
              }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" horizontal={false} />
              <XAxis
                type="number"
                domain={[-0.01, (dataMax) => Math.max(0.05, Math.ceil((dataMax + 0.01) * 20) / 20)]}
                tickFormatter={(v) => v.toFixed(2)}
                tick={{ fontSize: isCompact ? 11 : 12, fill: '#445553' }}
                label={{
                  value: isCompact ? 'Mean ROC-AUC Drop' : 'Mean ROC-AUC Drop When Shuffled',
                  position: 'insideBottom',
                  offset: -12,
                  fontSize: 12,
                  fill: '#445553',
                  style: { textAnchor: 'middle' },
                }}
              />
              <YAxis
                type="category"
                dataKey="displayLabel"
                width={isCompact ? 112 : 185}
                tick={{ fontSize: 12, fill: '#162322' }}
              />
              <Tooltip
                content={
                  <ChartTooltip
                    labelFormatter={(_label, payload) => payload?.[0]?.payload?.label || ''}
                    valueFormatter={(val, _name, props) => [
                      `${Number(val).toFixed(4)} ± ${props.payload.importance_std.toFixed(4)}`,
                      'Mean ROC-AUC drop',
                    ]}
                  />
                }
              />
              <ReferenceLine x={0} stroke="#64748B" />
              <Bar dataKey="importance_mean" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                {chartData.map((item) => (
                  <Cell
                    key={item.feature}
                    fill={
                      item.importance_mean > 0.05
                        ? '#0F6B66'
                        : item.importance_mean > 0.01
                          ? '#2C8E88'
                          : item.importance_mean > 0
                            ? '#98CBC7'
                            : '#CBD5E1'
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      {/* Exact Table + Interpretation */}
      <div className="grid gap-6 lg:grid-cols-12 items-start">
        <Card className="lg:col-span-7 overflow-hidden">
          <div className="px-4 sm:px-5 py-4 border-b border-line">
            <h3 className="text-[15px] font-semibold text-ink">Exact Permutation Scores</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left min-w-[420px]">
              <thead className="bg-surface-subtle text-ink-secondary uppercase tracking-wider">
                <tr>
                  <th scope="col" className="px-4 sm:px-5 py-3">Rank</th>
                  <th scope="col" className="px-4 sm:px-5 py-3">Feature</th>
                  <th scope="col" className="px-4 sm:px-5 py-3 text-right">Mean ROC-AUC Drop</th>
                  <th scope="col" className="px-4 sm:px-5 py-3 text-right">Std Dev</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/80 tabular-nums">
                {items.map((item, idx) => (
                  <tr key={item.feature} className="hover:bg-surface-subtle/50">
                    <td className="px-4 sm:px-5 py-3 font-medium text-ink-muted">#{idx + 1}</td>
                    <td className="px-4 sm:px-5 py-3 font-medium text-ink">{item.label}</td>
                    <td className="px-4 sm:px-5 py-3 text-right font-mono text-ink">
                      {item.importance_mean >= 0 ? '+' : ''}
                      {item.importance_mean.toFixed(4)}
                    </td>
                    <td className="px-4 sm:px-5 py-3 text-right font-mono text-ink-muted">
                      ±{item.importance_std.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <NoticeBanner
          variant="info"
          icon={Info}
          title="How to Interpret These Scores"
          className="lg:col-span-5"
        >
          <div className="space-y-2.5">
            <p>
              <strong>Permutation importance</strong> shuffles one column at a time on the test set
              and measures how much ROC-AUC drops. Larger drops indicate features the model relies on
              most heavily for ranking risk.
            </p>
            <p>
              <strong>Glucose (2-hr OGTT) dominates</strong> because 2-hour post-load glucose is
              directly tied to the WHO diagnostic definition used to label the 5-year outcome. That
              is why leaving Glucose blank makes individual estimates much less reliable.
            </p>
            <p>
              <strong>Low marginal importance does not mean zero biological relevance:</strong>{' '}
              features like Insulin (48.7% missing) and SkinThickness (29.6% missing) are heavily
              imputed and correlated with Glucose and BMI, so permuting them individually causes
              smaller ROC-AUC drops.
            </p>
          </div>
        </NoticeBanner>
      </div>
    </div>
  );
}
