import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Info,
  Activity,
  RotateCcw,
  Sparkles,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import { api } from '../api';

const OPTIONAL_FEATURES = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'];

const INITIAL_VALUES = {
  Pregnancies: '2',
  Glucose: '120',
  BloodPressure: '72',
  SkinThickness: '29',
  Insulin: '125',
  BMI: '32.0',
  DiabetesPedigreeFunction: '0.38',
  Age: '29',
};

export default function PredictionForm({ metadata }) {
  const [form, setForm] = useState(INITIAL_VALUES);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);

  // Seed default inputs from training medians once metadata loads
  useEffect(() => {
    if (!metadata?.training_feature_ranges) return;
    const r = metadata.training_feature_ranges;
    setForm({
      Pregnancies: String(Math.round(r.Pregnancies?.median ?? 3)),
      Glucose: String(Math.round(r.Glucose?.median ?? 117)),
      BloodPressure: String(Math.round(r.BloodPressure?.median ?? 72)),
      SkinThickness: String(Math.round(r.SkinThickness?.median ?? 29)),
      Insulin: String(Math.round(r.Insulin?.median ?? 125)),
      BMI: String(Number(r.BMI?.median ?? 32.4).toFixed(1)),
      DiabetesPedigreeFunction: String(Number(r.DiabetesPedigreeFunction?.median ?? 0.38).toFixed(3)),
      Age: String(Math.round(r.Age?.median ?? 29)),
    });
  }, [metadata]);

  const featureOrder = metadata?.features || Object.keys(INITIAL_VALUES);
  const featMeta = metadata?.feature_metadata || {};
  const ranges = metadata?.training_feature_ranges || {};

  const handleChange = (name, value) => {
    setForm((prev) => ({ ...prev, [name]: value }));
    if (fieldErrors[name]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[name];
        return next;
      });
    }
  };

  const applyProfile = (mode) => {
    setError(null);
    setFieldErrors({});
    setResult(null);
    const r = metadata?.training_feature_ranges || {};
    if (mode === 'median') {
      setForm({
        Pregnancies: String(Math.round(r.Pregnancies?.median ?? 3)),
        Glucose: String(Math.round(r.Glucose?.median ?? 117)),
        BloodPressure: String(Math.round(r.BloodPressure?.median ?? 72)),
        SkinThickness: String(Math.round(r.SkinThickness?.median ?? 29)),
        Insulin: String(Math.round(r.Insulin?.median ?? 125)),
        BMI: String(Number(r.BMI?.median ?? 32.4).toFixed(1)),
        DiabetesPedigreeFunction: String(Number(r.DiabetesPedigreeFunction?.median ?? 0.38).toFixed(3)),
        Age: String(Math.round(r.Age?.median ?? 29)),
      });
    } else if (mode === 'missing_demo') {
      setForm((prev) => ({
        ...prev,
        Glucose: '',
        BloodPressure: '',
        SkinThickness: '',
        Insulin: '',
        BMI: '',
      }));
    } else if (mode === 'underage_demo') {
      setForm((prev) => ({
        ...prev,
        Age: '18',
      }));
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    setFieldErrors({});
    setLoading(true);

    const payload = {};
    const localErrors = {};

    for (const col of featureOrder) {
      const raw = (form[col] ?? '').trim();
      const isOptional = OPTIONAL_FEATURES.includes(col);
      if (raw === '') {
        if (isOptional) {
          payload[col] = null;
        } else {
          localErrors[col] = 'This field is required.';
        }
        continue;
      }
      const num = Number(raw);
      if (Number.isNaN(num)) {
        localErrors[col] = 'Please enter a valid number.';
        continue;
      }
      if (featMeta[col]?.input_type === 'int') {
        if (!Number.isInteger(num)) {
          localErrors[col] = 'Please enter a whole number.';
          continue;
        }
      }
      payload[col] = num;
    }

    if (Object.keys(localErrors).length > 0) {
      setFieldErrors(localErrors);
      setError('Please fix the highlighted fields.');
      setLoading(false);
      return;
    }

    try {
      const data = await api.predict(payload);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Prediction request failed.');
      if (err.fields?.length) {
        const mapped = {};
        for (const f of err.fields) {
          mapped[f.field] = f.message;
        }
        setFieldErrors(mapped);
      }
    } finally {
      setLoading(false);
    }
  };

  const thresholdPct = result ? Math.round(result.threshold * 1000) / 10 : metadata?.threshold ? Math.round(metadata.threshold * 1000) / 10 : 50;

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      {/* Left: Input Form */}
      <form
        onSubmit={handleSubmit}
        className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 shadow-sm p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 mb-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Enter Study Measurements</h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Leave <span className="font-medium text-slate-700">Glucose, Blood Pressure, Skin Thickness, Insulin, or BMI</span> blank to impute with the training median.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => applyProfile('median')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 transition cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset Medians
            </button>
            <button
              type="button"
              onClick={() => applyProfile('missing_demo')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 transition cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" /> Blank Optional Demo
            </button>
            <button
              type="button"
              onClick={() => applyProfile('underage_demo')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-indigo-50 hover:bg-indigo-100 text-indigo-800 border border-indigo-200 transition cursor-pointer"
            >
              Age &lt; 21 Demo
            </button>
          </div>
        </div>

        {/* OGTT Callout */}
        <div className="mb-5 flex gap-2.5 rounded-xl bg-teal-50/70 border border-teal-200 p-3.5 text-xs text-teal-900">
          <Info className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
          <p>
            <strong>2-hour OGTT values required:</strong> In this dataset, <strong>Glucose</strong> and <strong>Insulin</strong> are measured <strong>2 hours after an oral glucose tolerance test (OGTT)</strong> — they are <em>not</em> fasting blood values.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          {featureOrder.map((col) => {
            const meta = featMeta[col] || { label: col, unit: '', description: '' };
            const range = ranges[col];
            const isOptional = OPTIONAL_FEATURES.includes(col);
            const val = form[col] ?? '';
            const numVal = val !== '' ? Number(val) : null;
            const isLiveOutOfRange =
              range &&
              numVal !== null &&
              !Number.isNaN(numVal) &&
              !(isOptional && numVal === 0) &&
              (numVal < range.min || numVal > range.max);
            const isBlank = isOptional && (val.trim() === '' || Number(val) === 0);

            return (
              <div key={col} className="flex flex-col">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <label htmlFor={`field-${col}`} className="text-sm font-medium text-slate-800">
                    {meta.label}
                  </label>
                  <span className="text-[11px] font-medium px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">
                    {isOptional ? 'Optional' : 'Required'}
                  </span>
                </div>
                <div className="relative">
                  <input
                    id={`field-${col}`}
                    type="number"
                    step={meta.input_type === 'int' ? '1' : 'any'}
                    placeholder={
                      isOptional
                        ? `Blank → median ${range ? range.median : ''}`
                        : range
                          ? `e.g. ${range.median}`
                          : ''
                    }
                    value={val}
                    onChange={(e) => handleChange(col, e.target.value)}
                    className={`w-full rounded-xl border px-3.5 py-2.5 pr-16 text-sm tabular-nums transition focus:outline-none focus:ring-2 ${
                      fieldErrors[col]
                        ? 'border-rose-400 bg-rose-50/40 focus:ring-rose-200'
                        : col === 'Glucose' && isBlank
                          ? 'border-amber-400 bg-amber-50/40 focus:ring-amber-200'
                          : isLiveOutOfRange
                            ? 'border-amber-300 bg-amber-50/20 focus:ring-amber-200'
                            : 'border-slate-300 bg-white focus:border-teal-500 focus:ring-teal-100'
                    }`}
                  />
                  <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400 pointer-events-none">
                    {meta.unit}
                  </span>
                </div>
                {fieldErrors[col] ? (
                  <p className="mt-1 text-xs text-rose-600">{fieldErrors[col]}</p>
                ) : (
                  <p className="mt-1 text-[11px] text-slate-500">
                    {range ? `Training range: ${range.min}–${range.max}` : meta.description}
                    {col === 'Glucose' && isBlank && (
                      <span className="block text-amber-700 font-medium">
                        Missing Glucose makes the estimate much less reliable.
                      </span>
                    )}
                    {isLiveOutOfRange && (
                      <span className="block text-amber-700 font-medium">
                        Outside training range — estimate will be extrapolated.
                      </span>
                    )}
                  </p>
                )}
              </div>
            );
          })}
        </div>

        {error && (
          <div className="mt-4 flex items-start gap-2 rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="mt-6 w-full inline-flex items-center justify-center gap-2 rounded-xl bg-teal-700 hover:bg-teal-800 disabled:bg-teal-400 text-white font-semibold py-3 px-4 text-sm shadow-sm transition cursor-pointer"
        >
          <Activity className="w-4 h-4" />
          {loading ? 'Calculating Educational Estimate…' : 'Calculate 5-Year Educational Risk Estimate'}
        </button>
      </form>

      {/* Right: Output Card */}
      <div className="lg:col-span-5 flex flex-col gap-4">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 flex-1">
          <h2 className="text-lg font-semibold text-slate-900 mb-1">Estimate Result</h2>
          <p className="text-xs text-slate-500 mb-5">
            Educational estimate of diabetes onset within 5 years in the Pima Indian adult female (21+) study cohort.
          </p>

          {!result ? (
            <div className="flex flex-col items-center justify-center text-center py-12 px-4 rounded-xl bg-slate-50 border border-dashed border-slate-200">
              <Activity className="w-8 h-8 text-slate-400 mb-2" />
              <p className="text-sm font-medium text-slate-700">No estimate calculated yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-xs">
                Submit measurements on the left to query the live FastAPI pipeline and inspect imputed values or warnings.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Primary Estimate Badge */}
              <div
                className={`rounded-xl p-4 border ${
                  result.prediction === 1
                    ? 'bg-rose-50 border-rose-200'
                    : 'bg-emerald-50 border-emerald-200'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span
                    className={`inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide ${
                      result.prediction === 1 ? 'text-rose-800' : 'text-emerald-800'
                    }`}
                  >
                    {result.prediction === 1 ? (
                      <AlertTriangle className="w-4 h-4" />
                    ) : (
                      <CheckCircle2 className="w-4 h-4" />
                    )}
                    {result.risk_label}
                  </span>
                  <span className="text-xs text-slate-600 tabular-nums">
                    Threshold: {thresholdPct}%
                  </span>
                </div>
                <div className="flex items-baseline gap-2 mt-2">
                  <span
                    className={`text-4xl font-bold tabular-nums ${
                      result.prediction === 1 ? 'text-rose-900' : 'text-emerald-900'
                    }`}
                  >
                    {result.probability_pct.toFixed(1)}%
                  </span>
                  <span className="text-xs text-slate-600">
                    estimated 5-year onset probability (study cohort)
                  </span>
                </div>

                {/* Probability bar with threshold marker */}
                <div className="mt-4">
                  <div className="relative h-3 w-full rounded-full bg-white/80 border border-slate-200 overflow-visible">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        result.prediction === 1 ? 'bg-rose-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, result.probability_pct))}%` }}
                    />
                    <div
                      className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-slate-900"
                      style={{ left: `${thresholdPct}%` }}
                      title={`Decision threshold: ${thresholdPct}%`}
                    />
                  </div>
                  <div className="flex justify-between text-[10px] text-slate-500 mt-1.5 tabular-nums">
                    <span>0%</span>
                    <span className="font-medium text-slate-700">Threshold ({thresholdPct}%)</span>
                    <span>100%</span>
                  </div>
                </div>
              </div>

              {/* Mandatory Disclaimer */}
              <div className="rounded-xl bg-slate-900 text-slate-100 p-3.5 text-xs leading-relaxed">
                <p className="font-semibold text-teal-300 mb-1">Educational Estimate — Not a Diagnosis</p>
                <p>{result.estimate_statement}</p>
                <p className="mt-1.5 text-slate-300">{result.population_note}</p>
              </div>

              {/* Imputed Features */}
              {result.imputed_features?.length > 0 && (
                <div className="rounded-xl bg-sky-50 border border-sky-200 p-3.5">
                  <h3 className="text-xs font-semibold text-sky-900 mb-2">
                    Imputed Missing Inputs ({result.imputed_features.length})
                  </h3>
                  <ul className="space-y-1 text-xs text-sky-800">
                    {result.imputed_features.map((item) => (
                      <li key={item.feature} className="flex items-center justify-between gap-2 tabular-nums">
                        <span>
                          <strong>{item.label}</strong> ({item.reason})
                        </span>
                        <span className="font-medium shrink-0">
                          → {item.imputed_value} {item.unit}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Warnings */}
              {result.warnings?.length > 0 && (
                <div className="space-y-2">
                  {result.warnings.map((w, idx) => (
                    <div
                      key={`${w.code}-${idx}`}
                      className={`flex gap-2 rounded-xl border p-3 text-xs ${
                        w.severity === 'high'
                          ? 'bg-rose-50 border-rose-300 text-rose-900 font-medium'
                          : w.severity === 'medium'
                            ? 'bg-amber-50 border-amber-300 text-amber-900'
                            : 'bg-slate-50 border-slate-200 text-slate-700'
                      }`}
                    >
                      <AlertTriangle
                        className={`w-4 h-4 shrink-0 mt-0.5 ${
                          w.severity === 'high'
                            ? 'text-rose-600'
                            : w.severity === 'medium'
                              ? 'text-amber-600'
                              : 'text-slate-500'
                        }`}
                      />
                      <span>{w.message}</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="pt-2 border-t border-slate-100 text-[11px] text-slate-500 space-y-1">
                <p>
                  <strong>Model:</strong> <span className="font-mono">{result.model_name}</span>
                </p>
                {result.post_test_amendment_note && (
                  <p className="text-amber-700">{result.post_test_amendment_note}</p>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
