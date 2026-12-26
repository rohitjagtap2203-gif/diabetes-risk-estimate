import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ReferenceLine,
} from 'recharts';
import { BarChart3, Info } from 'lucide-react';

export default function FeatureImportanceView({ featureImportance }) {
  if (!featureImportance) return null;

  const items = featureImportance.importances || [];

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
        <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-teal-700" />
              Permutation Feature Importance (Deployed Model)
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Mean drop in <strong>test ROC-AUC</strong> across {featureImportance.n_repeats} random permutations per feature — model:{' '}
              <span className="font-mono">{featureImportance.model_name}</span>.
            </p>
          </div>
          <span className="text-[11px] bg-slate-100 text-slate-600 px-2.5 py-1 rounded-full">
            Evaluated on: {featureImportance.evaluated_on}
          </span>
        </div>

        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={items}
              layout="vertical"
              margin={{ top: 10, right: 32, left: 40, bottom: 10 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
              <XAxis
                type="number"
                tickFormatter={(v) => v.toFixed(2)}
                label={{ value: 'Mean ROC-AUC Drop When Shuffled', position: 'insideBottom', offset: -6, fontSize: 11 }}
              />
              <YAxis
                type="category"
                dataKey="label"
                width={175}
                tick={{ fontSize: 12 }}
              />
              <Tooltip
                formatter={(val, _name, props) => [
                  `${Number(val).toFixed(4)} ± ${props.payload.importance_std.toFixed(4)}`,
                  'Mean ROC-AUC drop',
                ]}
              />
              <ReferenceLine x={0} stroke="#64748b" />
              <Bar dataKey="importance_mean" radius={[0, 6, 6, 0]}>
                {items.map((item) => (
                  <Cell
                    key={item.feature}
                    fill={
                      item.importance_mean > 0.05
                        ? '#0f766e'
                        : item.importance_mean > 0.01
                          ? '#14b8a6'
                          : item.importance_mean > 0
                            ? '#99f6e4'
                            : '#cbd5e1'
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Table + Interpretation */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-100">
            <h3 className="text-sm font-semibold text-slate-900">Exact Permutation Scores</h3>
          </div>
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider">
              <tr>
                <th className="px-5 py-2.5">Rank</th>
                <th className="px-5 py-2.5">Feature</th>
                <th className="px-5 py-2.5 text-right">Mean ROC-AUC Drop</th>
                <th className="px-5 py-2.5 text-right">Std Dev</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {items.map((item, idx) => (
                <tr key={item.feature} className="hover:bg-slate-50">
                  <td className="px-5 py-2.5 font-medium text-slate-500">#{idx + 1}</td>
                  <td className="px-5 py-2.5 font-medium text-slate-800">{item.label}</td>
                  <td className="px-5 py-2.5 text-right font-mono">
                    {item.importance_mean >= 0 ? '+' : ''}
                    {item.importance_mean.toFixed(4)}
                  </td>
                  <td className="px-5 py-2.5 text-right font-mono text-slate-500">
                    ±{item.importance_std.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="lg:col-span-5 bg-teal-50/60 rounded-2xl border border-teal-200 p-5 text-xs text-teal-950 space-y-3">
          <h3 className="text-sm font-semibold flex items-center gap-2">
            <Info className="w-4 h-4 text-teal-700" />
            How to Interpret These Scores
          </h3>
          <p>
            <strong>Permutation importance</strong> shuffles one column at a time on the test set and measures how much ROC-AUC drops. Larger drops indicate features the model relies on most heavily for ranking risk.
          </p>
          <p>
            <strong>Glucose (2-hr OGTT) dominates</strong> because 2-hour post-load glucose is directly tied to the WHO diagnostic definition of diabetes used to label the 5-year outcome. That is why leaving Glucose blank makes individual estimates much less reliable.
          </p>
          <p>
            <strong>Low marginal importance does not mean zero biological relevance:</strong> features like Insulin (48.7% missing) and SkinThickness (29.6% missing) are heavily imputed and correlated with Glucose and BMI, so permuting them individually causes smaller ROC-AUC drops.
          </p>
        </div>
      </div>
    </div>
  );
}
