import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Info,
  Loader2,
  RotateCcw,
  Sparkles,
  UserRound,
  HeartPulse,
} from 'lucide-react';
import { api } from '../api';
import { Card, EmptyState, NoticeBanner } from './ui';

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

const FIELD_GROUPS = [
  {
    id: 'ogtt',
    title: '2-Hour OGTT Lab Values',
    description: 'Leave blank if you do not have 2-hour oral glucose tolerance test results.',
    icon: FlaskConical,
    fields: ['Glucose', 'Insulin'],
    showOgttNote: true,
  },
  {
    id: 'body',
    title: 'Body Measurements & Blood Pressure',
    description: 'Optional clinical measurements; blank values use the training-set median.',
    icon: HeartPulse,
    fields: ['BloodPressure', 'BMI', 'SkinThickness'],
  },
  {
    id: 'demographics',
    title: 'Demographics & History',
    description: 'Required inputs used for every risk estimate.',
    icon: UserRound,
    fields: ['Age', 'Pregnancies', 'DiabetesPedigreeFunction'],
  },
];

function buildMedianForm(metadata) {
  const r = metadata?.training_feature_ranges || {};
  return {
    Pregnancies: String(Math.round(r.Pregnancies?.median ?? 3)),
    Glucose: String(Math.round(r.Glucose?.median ?? 117)),
    BloodPressure: String(Math.round(r.BloodPressure?.median ?? 72)),
    SkinThickness: String(Math.round(r.SkinThickness?.median ?? 29)),
    Insulin: String(Math.round(r.Insulin?.median ?? 125)),
    BMI: String(Number(r.BMI?.median ?? 32.4).toFixed(1)),
    DiabetesPedigreeFunction: String(Number(r.DiabetesPedigreeFunction?.median ?? 0.3825).toFixed(3)),
    Age: String(Math.round(r.Age?.median ?? 29)),
  };
}

export default function PredictionForm({ metadata }) {
  const [form, setForm] = useState(() =>
    metadata?.training_feature_ranges ? buildMedianForm(metadata) : INITIAL_VALUES
  );
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [stickyTop, setStickyTop] = useState(140);
  const [canStick, setCanStick] = useState(false);
  const resultCardRef = useRef(null);

  useEffect(() => {
    const measure = () => {
      const card = resultCardRef.current;
      if (!card || typeof window === 'undefined') {
        setCanStick(false);
        return;
      }
      const isDesktop = window.innerWidth >= 1024;
      if (!isDesktop) {
        setCanStick(false);
        return;
      }
      const header = document.querySelector('header');
      const headerHeight = header ? Math.ceil(header.getBoundingClientRect().height) : 124;
      const topOffset = headerHeight + 16;
      const cardHeight = card.getBoundingClientRect().height;
      setStickyTop(topOffset);
      setCanStick(cardHeight <= window.innerHeight - topOffset - 16);
    };

    measure();
    window.addEventListener('resize', measure);

    let ro;
    if (typeof ResizeObserver !== 'undefined' && resultCardRef.current) {
      ro = new ResizeObserver(measure);
      ro.observe(resultCardRef.current);
      const header = document.querySelector('header');
      if (header) ro.observe(header);
    }

    return () => {
      window.removeEventListener('resize', measure);
      if (ro) ro.disconnect();
    };
  }, [result, loading, metadata]);

  const featureOrder = metadata?.features || Object.keys(INITIAL_VALUES);
  const featMeta = metadata?.feature_metadata || {};
  const ranges = metadata?.training_feature_ranges || {};
  const amendmentNote =
    result?.post_test_amendment_note ||
    (metadata?.post_test_amendment?.amended ? metadata.post_test_amendment.caveat : null);

  const handleChange = (name, value) => {
    setForm((prev) => ({ ...prev, [name]: value }));
    setResult(null);
    if (error) setError(null);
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
    if (mode === 'median') {
      setForm(buildMedianForm(metadata));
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
      if (featMeta[col]?.input_type === 'int' && !Number.isInteger(num)) {
        localErrors[col] = 'Please enter a whole number.';
        continue;
      }
      payload[col] = num;
    }

    if (Object.keys(localErrors).length > 0) {
      setResult(null);
      setFieldErrors(localErrors);
      setError('Please fix the highlighted fields.');
      setLoading(false);
      return;
    }

    try {
      const data = await api.predict(payload);
      setResult(data);
    } catch (err) {
      setResult(null);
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

  const thresholdPct = result
    ? Math.round(result.threshold * 1000) / 10
    : metadata?.threshold
      ? Math.round(metadata.threshold * 1000) / 10
      : 50;
  const thresholdText = thresholdPct.toFixed(1);

  // Render any unexpected feature not listed in FIELD_GROUPS safely inside Demographics
  const groupedSet = new Set(FIELD_GROUPS.flatMap((g) => g.fields));
  const extraFeatures = featureOrder.filter((col) => !groupedSet.has(col));

  const renderField = (col) => {
    const meta = featMeta[col] || { label: col, unit: '', description: '' };
    const range = ranges[col];
    const isOptional = OPTIONAL_FEATURES.includes(col);
    const val = form[col] ?? '';
    const numVal = val.trim() !== '' ? Number(val) : null;
    const isLiveOutOfRange =
      range &&
      numVal !== null &&
      !Number.isNaN(numVal) &&
      !(isOptional && numVal === 0) &&
      (numVal < range.min || numVal > range.max);
    const isBlank = isOptional && (val.trim() === '' || Number(val) === 0);
    const fieldError = fieldErrors[col];

    const helpId = `help-${col}`;
    const errorId = `error-${col}`;
    const describedBy = [helpId, fieldError ? errorId : null].filter(Boolean).join(' ');

    const borderTone = fieldError
      ? 'border-danger-icon bg-danger-bg/40 focus-within:ring-2 focus-within:ring-danger-border'
      : col === 'Glucose' && isBlank
        ? 'border-warn-icon bg-warn-bg/50 focus-within:ring-2 focus-within:ring-warn-border'
        : isLiveOutOfRange
          ? 'border-warn-icon/80 bg-warn-bg/30 focus-within:ring-2 focus-within:ring-warn-border'
          : 'border-line-strong bg-surface focus-within:border-brand focus-within:ring-2 focus-within:ring-brand-soft';

    return (
      <div key={col} className="flex flex-col min-w-0">
        <div className="flex items-start justify-between gap-2 mb-1.5">
          <label htmlFor={`field-${col}`} className="text-sm font-medium text-ink leading-snug">
            {meta.label}
          </label>
          <span
            className={`shrink-0 text-xs font-medium px-2 py-0.5 rounded-full ${
              isOptional
                ? 'bg-surface-subtle text-ink-secondary'
                : 'bg-brand-soft text-brand'
            }`}
          >
            {isOptional ? 'Optional' : 'Required'}
          </span>
        </div>

        <div
          className={`flex items-stretch rounded-xl border transition overflow-hidden ${borderTone}`}
        >
          <input
            id={`field-${col}`}
            type="number"
            step={meta.input_type === 'int' ? '1' : 'any'}
            placeholder={
              isOptional
                ? range
                  ? `Blank → ${range.median}`
                  : 'Leave blank to impute'
                : range
                  ? `e.g. ${range.median}`
                  : ''
            }
            value={val}
            aria-invalid={Boolean(fieldError)}
            aria-describedby={describedBy}
            onChange={(e) => handleChange(col, e.target.value)}
            className="w-full min-w-0 bg-transparent px-3.5 py-2.5 min-h-[44px] text-sm text-ink placeholder:text-ink-muted tabular-nums focus:outline-none"
          />
          {meta.unit && (
            <span
              className="inline-flex items-center px-3 text-xs font-medium text-ink-secondary bg-surface-subtle border-l border-line whitespace-nowrap select-none"
              aria-hidden="true"
            >
              {meta.unit}
            </span>
          )}
        </div>

        {fieldError && (
          <p id={errorId} role="alert" className="mt-1.5 text-xs font-medium text-danger-text">
            {fieldError}
          </p>
        )}

        <div id={helpId} className="mt-1.5 text-xs text-ink-muted leading-relaxed space-y-1">
          {meta.description && <p>{meta.description}</p>}
          {range && (
            <p className="tabular-nums text-ink-secondary">
              Study range: {range.min}–{range.max}
              {meta.unit ? ` ${meta.unit}` : ''}
            </p>
          )}
          {col === 'Glucose' && isBlank && (
            <p className="text-warn-text font-medium">
              Missing Glucose makes the estimate much less reliable.
            </p>
          )}
          {isLiveOutOfRange && (
            <p className="text-warn-text font-medium">
              Outside training range — estimate will be extrapolated.
            </p>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="grid gap-6 lg:grid-cols-12 items-start">
      {/* Left: Grouped Input Form */}
      <form
        onSubmit={handleSubmit}
        noValidate
        className="lg:col-span-7 bg-surface rounded-2xl border border-line shadow-[0_1px_2px_rgba(22,35,34,0.04)] p-4 sm:p-6 space-y-6"
      >
        <div className="space-y-4">
          <div>
            <h2 className="text-xl font-semibold text-ink tracking-tight">
              Enter Study Measurements
            </h2>
            <p className="text-sm text-ink-secondary mt-1 leading-relaxed">
              Provide available measurements below. Optional fields left blank are imputed with the
              training-set median.
            </p>
          </div>

          <div
            role="group"
            aria-label="Example values"
            className="flex flex-wrap items-center gap-2 pt-1"
          >
            <span className="text-xs font-medium text-ink-secondary mr-1">
              Example values:
            </span>
            <button
              type="button"
              onClick={() => applyProfile('median')}
              className="inline-flex items-center gap-1.5 px-3 py-2 min-h-[38px] rounded-lg text-xs font-medium bg-surface-subtle hover:bg-line text-ink transition cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Study medians
            </button>
            <button
              type="button"
              onClick={() => applyProfile('missing_demo')}
              className="inline-flex items-center gap-1.5 px-3 py-2 min-h-[38px] rounded-lg text-xs font-medium bg-warn-bg hover:bg-warn-border/50 text-warn-text border border-warn-border transition cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
              Missing labs example
            </button>
            <button
              type="button"
              onClick={() => applyProfile('underage_demo')}
              className="inline-flex items-center gap-1.5 px-3 py-2 min-h-[38px] rounded-lg text-xs font-medium bg-surface hover:bg-surface-subtle text-ink-secondary border border-line-strong transition cursor-pointer"
            >
              Age under 21 example
            </button>
          </div>
        </div>

        {/* Input Groups */}
        <div className="space-y-6">
          {FIELD_GROUPS.map((group) => {
            const GroupIcon = group.icon;
            const visibleFields = [
              ...group.fields.filter((col) => featureOrder.includes(col)),
              ...(group.id === 'demographics' ? extraFeatures : []),
            ];
            if (visibleFields.length === 0) return null;

            return (
              <fieldset
                key={group.id}
                className="rounded-xl border border-line bg-canvas/50 p-4 sm:p-5 space-y-4"
              >
                <legend className="sr-only">{group.title}</legend>
                <div className="flex items-start gap-2.5">
                  <GroupIcon className="w-4 h-4 text-brand shrink-0 mt-0.5" aria-hidden="true" />
                  <div>
                    <h3 className="text-sm font-semibold text-ink">{group.title}</h3>
                    <p className="text-xs text-ink-muted mt-0.5">{group.description}</p>
                  </div>
                </div>

                {group.showOgttNote && (
                  <NoticeBanner variant="info" icon={Info} className="p-3.5 rounded-xl">
                    <p>
                      <strong>Optional fields — 2-hour OGTT results only:</strong> You may leave{' '}
                      <strong>Glucose</strong> and <strong>Insulin</strong> blank, but any values
                      entered must be measured{' '}
                      <strong>2 hours after an oral glucose tolerance test (OGTT)</strong> — they
                      are <em>not</em> fasting blood values.
                    </p>
                  </NoticeBanner>
                )}

                <div className="grid gap-4 sm:grid-cols-2">
                  {visibleFields.map((col) => renderField(col))}
                </div>
              </fieldset>
            );
          })}
        </div>

        {error && (
          <NoticeBanner variant="danger" title="Could not calculate estimate">
            {error}
          </NoticeBanner>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-brand hover:bg-brand-hover disabled:opacity-60 text-white font-semibold py-3 px-4 min-h-[48px] text-sm shadow-sm transition cursor-pointer"
        >
          {loading ? (
            <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
          ) : (
            <Activity className="w-4 h-4" aria-hidden="true" />
          )}
          {loading
            ? 'Calculating Educational Estimate…'
            : 'Calculate 5-Year Educational Risk Estimate'}
        </button>
      </form>

      {/* Right: Result Card (sticky only when the entire card fits in the viewport, no inner scroll) */}
      <div
        ref={resultCardRef}
        aria-live="polite"
        aria-busy={loading}
        style={canStick ? { top: `${stickyTop}px` } : undefined}
        className={`lg:col-span-5 ${canStick ? 'lg:sticky' : ''}`}
      >
        <Card className="p-4 sm:p-6 space-y-4">
          <div>
            <h2 className="text-xl font-semibold text-ink tracking-tight">Estimate Result</h2>
            <p className="text-xs text-ink-muted mt-1 leading-relaxed">
              Educational estimate of diabetes onset within 5 years in the Pima Indian adult female
              (21+) study cohort.
            </p>
          </div>

          {loading ? (
            <div className="rounded-xl bg-surface-subtle border border-line p-8 flex flex-col items-center justify-center text-center">
              <Loader2 className="w-7 h-7 animate-spin text-brand mb-3" aria-hidden="true" />
              <p className="text-sm font-semibold text-ink">Calculating estimate…</p>
              <p className="text-xs text-ink-secondary mt-1">
                Checking inputs for imputation and training-range warnings.
              </p>
            </div>
          ) : !result ? (
            <EmptyState
              icon={Activity}
              title="No estimate calculated yet"
              description={`Submit your measurements to view the estimated 5-year probability compared against the ${thresholdText}% study threshold, along with any imputation or range warnings.`}
            />
          ) : (
            <div className="space-y-4">
              {/* Primary Estimate Summary */}
              <div
                className={`rounded-xl p-4 sm:p-5 border ${
                  result.prediction === 1
                    ? 'bg-elevated-bg border-elevated-border'
                    : 'bg-lower-bg border-lower-border'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide ${
                      result.prediction === 1 ? 'text-elevated-text' : 'text-lower-text'
                    }`}
                  >
                    {result.prediction === 1 ? (
                      <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
                    ) : (
                      <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                    )}
                    {result.risk_label}
                  </span>
                  <span className="text-xs font-medium text-ink-secondary tabular-nums">
                    Threshold: {thresholdText}%
                  </span>
                </div>

                <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 mt-3">
                  <span
                    className={`text-4xl font-semibold tracking-tight tabular-nums ${
                      result.prediction === 1 ? 'text-elevated-text' : 'text-lower-text'
                    }`}
                  >
                    {result.probability_pct.toFixed(1)}%
                  </span>
                  <span className="text-xs text-ink-secondary leading-snug">
                    estimated 5-year onset probability
                  </span>
                </div>

                <p className="mt-2.5 text-xs sm:text-[13px] text-ink leading-relaxed">
                  {result.prediction === 1 ? (
                    <>
                      This estimate is <strong>at or above the {thresholdText}% study threshold</strong>.
                      It is an educational risk estimate, not a medical diagnosis.
                    </>
                  ) : (
                    <>
                      This estimate is <strong>below the {thresholdText}% study threshold</strong>.
                    </>
                  )}
                </p>

                {result.prediction === 0 && (
                  <p className="mt-2 text-xs text-ink-secondary leading-relaxed">
                    A lower estimate does not rule out diabetes, and this model misses some cases.
                    Speak with a healthcare professional if you have symptoms or concerns.
                  </p>
                )}

                {/* Accessible Probability Scale */}
                <div className="mt-4">
                  <div
                    role="img"
                    aria-label={`Estimated probability ${result.probability_pct.toFixed(1)}% compared to study threshold ${thresholdText}%`}
                    className="relative h-3 w-full rounded-full bg-surface border border-line overflow-visible"
                  >
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        result.prediction === 1 ? 'bg-elevated-bar' : 'bg-brand'
                      }`}
                      style={{
                        width: `${Math.min(100, Math.max(2, result.probability_pct))}%`,
                      }}
                    />
                    <div
                      className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-ink"
                      style={{ left: `${thresholdPct}%` }}
                      title={`Study threshold: ${thresholdText}%`}
                    />
                  </div>
                  <div className="flex justify-between text-xs text-ink-secondary mt-2 tabular-nums">
                    <span>0%</span>
                    <span className="font-medium text-ink">Threshold ({thresholdText}%)</span>
                    <span>100%</span>
                  </div>
                </div>
              </div>

              {/* Imputed Features */}
              {result.imputed_features?.length > 0 && (
                <NoticeBanner
                  variant="info"
                  title={`Imputed Missing Inputs (${result.imputed_features.length})`}
                >
                  <ul className="space-y-1.5 mt-1">
                    {result.imputed_features.map((item) => (
                      <li
                        key={item.feature}
                        className="flex flex-wrap items-baseline justify-between gap-2 tabular-nums"
                      >
                        <span>
                          <strong>{item.label}</strong> ({item.reason})
                        </span>
                        <span className="font-semibold text-ink">
                          → {item.imputed_value} {item.unit}
                        </span>
                      </li>
                    ))}
                  </ul>
                </NoticeBanner>
              )}

              {/* Warnings */}
              {result.warnings?.length > 0 && (
                <div className="space-y-2.5">
                  {result.warnings.map((w, idx) => (
                    <NoticeBanner
                      key={`${w.code}-${idx}`}
                      variant={
                        w.severity === 'high'
                          ? 'danger'
                          : w.severity === 'medium'
                            ? 'warning'
                            : 'neutral'
                      }
                      icon={AlertTriangle}
                      className="p-3.5 rounded-xl"
                    >
                      <span className={w.severity === 'high' ? 'font-medium' : ''}>
                        {w.message}
                      </span>
                    </NoticeBanner>
                  ))}
                </div>
              )}

              {/* Educational / Population / OGTT Notes */}
              <NoticeBanner variant="neutral" title="Educational Estimate — Not a Diagnosis">
                <p>{result.estimate_statement}</p>
                <p className="mt-1.5">{result.population_note}</p>
                <p className="mt-1.5">{result.ogtt_note}</p>
              </NoticeBanner>

              <p className="text-xs text-ink-muted pt-1 border-t border-line">
                Model: <span className="font-mono text-ink-secondary">{result.model_name}</span>
              </p>
            </div>
          )}

          {/* Post-test amendment notice visible even before submitting */}
          {amendmentNote && (
            <NoticeBanner
              variant="warning"
              title="Post-Test Amendment Notice"
              className="p-3.5 rounded-xl"
            >
              {amendmentNote}
            </NoticeBanner>
          )}
        </Card>
      </div>
    </div>
  );
}
