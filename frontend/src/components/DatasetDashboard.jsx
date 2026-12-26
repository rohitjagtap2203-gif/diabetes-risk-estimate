import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChartCard, ChartTooltip, KpiCard, NoticeBanner } from './ui';

function corrColor(val) {
  if (val >= 0.7) return 'bg-[#0F6B66] text-white';
  if (val >= 0.4) return 'bg-[#2C8E88] text-white';
  if (val >= 0.2) return 'bg-[#CBE5E2] text-[#162322]';
  if (val > -0.2) return 'bg-surface-subtle text-ink-secondary';
  if (val > -0.4) return 'bg-[#F8DED3] text-[#7A3010]';
  return 'bg-[#C2521D] text-white';
}

const SHORT_NAMES = {
  Pregnancies: 'Preg',
  Glucose: 'Gluc',
  BloodPressure: 'BP',
  SkinThickness: 'Skin',
  Insulin: 'Ins',
  BMI: 'BMI',
  DiabetesPedigreeFunction: 'DPF',
  Age: 'Age',
  Outcome: 'Out',
};

export default function DatasetDashboard({ stats }) {
  const featureKeys = Object.keys(stats?.distributions || {});
  const [selectedFeature, setSelectedFeature] = useState(
    featureKeys.includes('Glucose') ? 'Glucose' : featureKeys[0] || ''
  );

  if (!stats) return null;

  const classData = [
    {
      name: 'No 5-yr onset (0)',
      count: stats.class_balance['0'].count,
      pct: stats.class_balance['0'].pct,
    },
    {
      name: '5-yr onset (1)',
      count: stats.class_balance['1'].count,
      pct: stats.class_balance['1'].pct,
    },
  ];

  const missingData = stats.missingness.map((m) => ({
    ...m,
    short: SHORT_NAMES[m.feature] || m.feature,
  }));

  const dist = stats.distributions[selectedFeature];
  const featSummary = stats.summary_stats[selectedFeature];
  const corr = stats.correlation_matrix_zero_as_nan;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-ink tracking-tight">Dataset Analytics</h2>
        <p className="text-sm text-ink-secondary mt-1">
          Overview of the NIDDK Pima Indians Diabetes cohort, missing-value encoding, and feature
          relationships.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Total Records"
          value={stats.n_rows}
          subtext={`${stats.n_columns} columns, ${stats.n_duplicates} duplicates`}
        />
        <KpiCard
          label="5-Year Positive Rate"
          value={`${stats.class_balance['1'].pct}%`}
          subtext={`${stats.class_balance['1'].count} onset / ${stats.class_balance['0'].count} no onset`}
          accent="brand"
        />
        <KpiCard
          label="Rows w/ Invalid Zeros"
          value={`${stats.rows_with_any_invalid_zero_pct}%`}
          subtext={`${stats.rows_with_any_invalid_zero} of ${stats.n_rows} rows affected`}
          accent="warn"
        />
        <KpiCard
          label="Study Cohort"
          value="Women 21+"
          subtext="Pima heritage · NIDDK · 2-hr OGTT labs"
        />
      </div>

      {/* Class Balance & Zero-Encoded Missingness */}
      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard
          title="Class Balance (5-Year Outcome)"
          subtitle="WHO criteria in the NIDDK cohort (e.g., 2-hr OGTT plasma glucose ≥ 200 mg/dL)."
          explanation="About one in three study records had recorded diabetes onset within 5 years, so this is a moderately imbalanced cohort."
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 12, fill: '#445553' }}
                />
                <YAxis
                  tick={{ fontSize: 12, fill: '#445553' }}
                />
                <Tooltip
                  content={
                    <ChartTooltip
                      valueFormatter={(v, _n, p) => [
                        `${v} rows (${p.payload.pct}%)`,
                        'Count',
                      ]}
                    />
                  }
                />
                <Bar dataKey="count" radius={[8, 8, 0, 0]} maxBarSize={96}>
                  <Cell fill="#0F6B66" />
                  <Cell fill="#C2521D" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Zero-Encoded Missingness (%)"
          subtitle="Amber bars show invalid zeros treated as missing; slate marks valid zero counts (Pregnancies=0)."
          explanation="Insulin and Skin Thickness contain the highest shares of missing values encoded as zero, requiring median imputation."
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={missingData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" vertical={false} />
                <XAxis
                  dataKey="short"
                  interval={0}
                  tick={{ fontSize: 11, fill: '#445553' }}
                  angle={-25}
                  textAnchor="end"
                  height={40}
                />
                <YAxis
                  unit="%"
                  tick={{ fontSize: 12, fill: '#445553' }}
                />
                <Tooltip
                  content={
                    <ChartTooltip
                      labelFormatter={(_label, payload) => payload?.[0]?.payload?.label || ''}
                      valueFormatter={(v, _n, p) => [
                        `${v}% (${p.payload.zero_count} rows) · ${p.payload.zero_means_missing ? 'Missing placeholder' : 'Valid'}`,
                        'Zeros',
                      ]}
                    />
                  }
                />
                <Bar dataKey="zero_pct" radius={[6, 6, 0, 0]}>
                  {missingData.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={
                        entry.zero_means_missing && entry.zero_count > 0
                          ? '#B4690E'
                          : '#94A3B8'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Feature Distribution Histogram */}
      {dist && (
        <ChartCard
          title="Feature Distribution by 5-Year Outcome"
          subtitle={
            dist.zero_excluded
              ? 'Invalid zeros excluded before binning (showing observed non-zero measurements).'
              : 'All recorded values included.'
          }
          action={
            <div className="flex items-center gap-2">
              <label
                htmlFor="feature-dist-select"
                className="text-xs font-medium text-ink-secondary whitespace-nowrap"
              >
                Feature:
              </label>
              <select
                id="feature-dist-select"
                value={selectedFeature}
                onChange={(e) => setSelectedFeature(e.target.value)}
                className="rounded-xl border border-line-strong bg-surface px-3 py-2 min-h-[40px] text-sm text-ink focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand-soft"
              >
                {featureKeys.map((col) => (
                  <option key={col} value={col}>
                    {stats.distributions[col].label}
                  </option>
                ))}
              </select>
            </div>
          }
          explanation={`Comparing observed ${dist.label} ranges highlights where 5-year onset records overlap with or diverge from non-onset records.`}
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dist.bins} margin={{ top: 10, right: 16, left: 0, bottom: 26 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#DCE4E2" vertical={false} />
                <XAxis
                  dataKey="range"
                  angle={-30}
                  textAnchor="end"
                  height={58}
                  tick={{ fontSize: 11, fill: '#445553' }}
                />
                <YAxis tick={{ fontSize: 12, fill: '#445553' }} />
                <Tooltip
                  content={
                    <ChartTooltip
                      labelFormatter={(label) => `Range: ${label}`}
                      valueFormatter={(val, name) => [`${val} rows`, name]}
                    />
                  }
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
                <Bar
                  dataKey="outcome_0"
                  name="No 5-yr onset (0)"
                  fill="#0F6B66"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="outcome_1"
                  name="5-yr onset (1)"
                  fill="#C2521D"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {featSummary && (
            <div className="mt-4 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-center bg-surface-subtle rounded-xl p-3 border border-line text-xs tabular-nums">
              <div>
                <span className="text-ink-muted block">Count</span>
                <strong className="text-ink">{featSummary.cleaned.count}</strong>
              </div>
              <div>
                <span className="text-ink-muted block">Min</span>
                <strong className="text-ink">{featSummary.cleaned.min}</strong>
              </div>
              <div>
                <span className="text-ink-muted block">Q1</span>
                <strong className="text-ink">{featSummary.cleaned.q1}</strong>
              </div>
              <div>
                <span className="text-ink-muted block">Median</span>
                <strong className="text-ink">{featSummary.cleaned.median}</strong>
              </div>
              <div>
                <span className="text-ink-muted block">Mean</span>
                <strong className="text-ink">{featSummary.cleaned.mean}</strong>
              </div>
              <div>
                <span className="text-ink-muted block">Max</span>
                <strong className="text-ink">{featSummary.cleaned.max}</strong>
              </div>
            </div>
          )}
        </ChartCard>
      )}

      {/* Correlation Matrix */}
      <ChartCard
        title="Pearson Correlation Matrix (Invalid Zeros as NaN)"
        subtitle="Pairwise linear correlations after converting invalid zeros in clinical columns to missing values."
        action={
          <div className="flex items-center gap-1.5 text-xs text-ink-secondary">
            <span>−1</span>
            <span className="w-4 h-3 rounded bg-[#C2521D]" aria-hidden="true" />
            <span className="w-4 h-3 rounded bg-[#F8DED3]" aria-hidden="true" />
            <span className="w-4 h-3 rounded bg-surface-subtle border border-line" aria-hidden="true" />
            <span className="w-4 h-3 rounded bg-[#CBE5E2]" aria-hidden="true" />
            <span className="w-4 h-3 rounded bg-[#0F6B66]" aria-hidden="true" />
            <span>+1</span>
          </div>
        }
        explanation="Teal cells move together positively and terracotta cells move in opposite directions; stronger values near 1 or −1 indicate tighter linear relationships."
      >
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-center border-collapse tabular-nums min-w-[520px]">
            <thead>
              <tr>
                <th scope="col" className="p-1.5 text-left text-ink-muted" />
                {corr.columns.map((col) => (
                  <th key={col} scope="col" className="p-1.5 font-medium text-ink-secondary">
                    {SHORT_NAMES[col] || col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {corr.columns.map((rowCol, rIdx) => (
                <tr key={rowCol}>
                  <th
                    scope="row"
                    className="p-1.5 text-left font-medium text-ink whitespace-nowrap"
                  >
                    {SHORT_NAMES[rowCol] || rowCol}
                  </th>
                  {corr.values[rIdx].map((val, cIdx) => (
                    <td key={`${rIdx}-${cIdx}`} className="p-0.5">
                      <div
                        className={`rounded-md py-1.5 px-1 font-medium ${corrColor(val)}`}
                        title={`${rowCol} vs ${corr.columns[cIdx]}: ${val.toFixed(3)}`}
                      >
                        {val.toFixed(2)}
                      </div>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>

      {/* Documentation & Limitations */}
      <NoticeBanner variant="warning" title="Dataset Origin, Population & Limitations">
        <p>
          <strong>Source:</strong> {stats.documentation.source}
        </p>
        <p>
          <strong>Population:</strong> {stats.documentation.population}
        </p>
        <p>
          <strong>Target (Outcome):</strong> {stats.documentation.target_definition}
        </p>
        <ul className="list-disc pl-5 space-y-1 pt-1">
          {stats.documentation.limitations.map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </NoticeBanner>
    </div>
  );
}
