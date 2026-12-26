import React, { useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  Cell,
} from 'recharts';
import { Database, AlertTriangle } from 'lucide-react';

function corrColor(val) {
  if (val >= 0.7) return 'bg-teal-700 text-white';
  if (val >= 0.4) return 'bg-teal-500 text-white';
  if (val >= 0.2) return 'bg-teal-200 text-teal-950';
  if (val > -0.2) return 'bg-slate-100 text-slate-700';
  if (val > -0.4) return 'bg-rose-100 text-rose-900';
  return 'bg-rose-400 text-white';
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
  const [selectedFeature, setSelectedFeature] = useState('Glucose');

  if (!stats) return null;

  const classData = [
    { name: 'Outcome 0 (No 5-yr Diabetes)', count: stats.class_balance['0'].count, pct: stats.class_balance['0'].pct },
    { name: 'Outcome 1 (5-yr Diabetes)', count: stats.class_balance['1'].count, pct: stats.class_balance['1'].pct },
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
      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">Total Records</p>
          <p className="text-3xl font-bold text-slate-900 mt-1 tabular-nums">{stats.n_rows}</p>
          <p className="text-xs text-slate-500 mt-1">{stats.n_columns} columns, {stats.n_duplicates} duplicates</p>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">5-Year Positive Rate</p>
          <p className="text-3xl font-bold text-teal-800 mt-1 tabular-nums">{stats.class_balance['1'].pct}%</p>
          <p className="text-xs text-slate-500 mt-1">{stats.class_balance['1'].count} positive / {stats.class_balance['0'].count} negative</p>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">Rows w/ Invalid Zeros</p>
          <p className="text-3xl font-bold text-amber-700 mt-1 tabular-nums">{stats.rows_with_any_invalid_zero_pct}%</p>
          <p className="text-xs text-slate-500 mt-1">{stats.rows_with_any_invalid_zero} of {stats.n_rows} rows affected</p>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">Study Cohort</p>
          <p className="text-lg font-bold text-slate-900 mt-1">Pima Women 21+</p>
          <p className="text-xs text-slate-500 mt-1">NIDDK • 2-hr OGTT labs</p>
        </div>
      </div>

      {/* Class Balance & Zero-Encoded Missingness */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Class Balance (5-Year Diabetes Outcome)</h3>
          <p className="text-xs text-slate-500 mb-4">
            Moderately imbalanced binary outcome (WHO criteria, e.g. 2-hr OGTT plasma glucose ≥ 200 mg/dL).
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v, _n, p) => [`${v} rows (${p.payload.pct}%)`, 'Count']} />
                <Bar dataKey="count" radius={[8, 8, 0, 0]}>
                  <Cell fill="#0f766e" />
                  <Cell fill="#e11d48" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Zero-Encoded Missingness (%)</h3>
          <p className="text-xs text-slate-500 mb-4">
            Amber bars = physiologically invalid zeros treated as missing; slate = valid count (<span className="font-mono">Pregnancies=0</span>).
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={missingData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="short" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip
                  formatter={(v, _n, p) => [
                    `${v}% (${p.payload.zero_count} rows) — ${p.payload.zero_means_missing ? 'Missing placeholder' : 'Valid'}`,
                    p.payload.label,
                  ]}
                />
                <Bar dataKey="zero_pct" radius={[6, 6, 0, 0]}>
                  {missingData.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={entry.zero_means_missing && entry.zero_count > 0 ? '#d97706' : '#94a3b8'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Feature Distribution Histogram */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Database className="w-4 h-4 text-teal-700" />
              Feature Distribution by 5-Year Outcome
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              {dist.zero_excluded
                ? 'Invalid zeros excluded before binning (showing observed non-zero measurements).'
                : 'All recorded values included.'}
            </p>
          </div>
          <select
            value={selectedFeature}
            onChange={(e) => setSelectedFeature(e.target.value)}
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-200"
          >
            {Object.keys(stats.distributions).map((col) => (
              <option key={col} value={col}>
                {stats.distributions[col].label}
              </option>
            ))}
          </select>
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={dist.bins} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="range"
                angle={-25}
                textAnchor="end"
                height={50}
                tick={{ fontSize: 10 }}
              />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="outcome_0" name="No Diabetes (0)" fill="#0f766e" radius={[4, 4, 0, 0]} />
              <Bar dataKey="outcome_1" name="Diabetes within 5 yrs (1)" fill="#e11d48" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {featSummary && (
          <div className="mt-4 grid grid-cols-2 sm:grid-cols-6 gap-2 text-center bg-slate-50 rounded-xl p-3 border border-slate-100 text-xs tabular-nums">
            <div><span className="text-slate-500 block">Count</span><strong>{featSummary.cleaned.count}</strong></div>
            <div><span className="text-slate-500 block">Min</span><strong>{featSummary.cleaned.min}</strong></div>
            <div><span className="text-slate-500 block">Q1</span><strong>{featSummary.cleaned.q1}</strong></div>
            <div><span className="text-slate-500 block">Median</span><strong>{featSummary.cleaned.median}</strong></div>
            <div><span className="text-slate-500 block">Mean</span><strong>{featSummary.cleaned.mean}</strong></div>
            <div><span className="text-slate-500 block">Max</span><strong>{featSummary.cleaned.max}</strong></div>
          </div>
        )}
      </div>

      {/* Correlation Matrix */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
        <h3 className="text-sm font-semibold text-slate-900">Pearson Correlation Matrix (Invalid Zeros as NaN)</h3>
        <p className="text-xs text-slate-500 mb-4">
          Pairwise correlations computed after converting invalid zeros in clinical columns to missing values.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-[11px] text-center border-collapse tabular-nums">
            <thead>
              <tr>
                <th className="p-1.5 text-left text-slate-500" />
                {corr.columns.map((col) => (
                  <th key={col} className="p-1.5 font-medium text-slate-600">
                    {SHORT_NAMES[col] || col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {corr.columns.map((rowCol, rIdx) => (
                <tr key={rowCol}>
                  <td className="p-1.5 text-left font-medium text-slate-700 whitespace-nowrap">
                    {SHORT_NAMES[rowCol] || rowCol}
                  </td>
                  {corr.values[rIdx].map((val, cIdx) => (
                    <td key={`${rIdx}-${cIdx}`} className="p-0.5">
                      <div
                        className={`rounded py-1.5 px-1 font-medium ${corrColor(val)}`}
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
      </div>

      {/* Documentation & Limitations */}
      <div className="bg-amber-50/70 rounded-2xl border border-amber-200 p-5">
        <h3 className="text-sm font-semibold text-amber-950 flex items-center gap-2 mb-2">
          <AlertTriangle className="w-4 h-4 text-amber-600" />
          Dataset Origin, Population & Limitations
        </h3>
        <p className="text-xs text-amber-900 mb-2">
          <strong>Source:</strong> {stats.documentation.source}
        </p>
        <p className="text-xs text-amber-900 mb-2">
          <strong>Population:</strong> {stats.documentation.population}
        </p>
        <p className="text-xs text-amber-900 mb-3">
          <strong>Target (Outcome):</strong> {stats.documentation.target_definition}
        </p>
        <ul className="list-disc pl-5 space-y-1 text-xs text-amber-900">
          {stats.documentation.limitations.map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
