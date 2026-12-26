import React from 'react';
import { AlertCircle, AlertTriangle, Info, ShieldAlert } from 'lucide-react';

export function Card({ children, className = '' }) {
  return (
    <div
      className={`bg-surface rounded-2xl border border-line shadow-[0_1px_2px_rgba(22,35,34,0.04)] ${className}`}
    >
      {children}
    </div>
  );
}

export function KpiCard({ label, value, subtext, accent = 'default' }) {
  const valueClass =
    accent === 'brand'
      ? 'text-brand'
      : accent === 'warn'
        ? 'text-warn-text'
        : accent === 'elevated'
          ? 'text-elevated-text'
          : 'text-ink';

  return (
    <Card className="p-4 sm:p-5 flex flex-col justify-between min-w-0">
      <p className="text-xs font-medium text-ink-secondary uppercase tracking-wide">
        {label}
      </p>
      <p className={`text-2xl sm:text-3xl font-semibold mt-1.5 tabular-nums tracking-tight break-words ${valueClass}`}>
        {value}
      </p>
      {subtext && (
        <p className="text-xs text-ink-muted mt-1.5 leading-snug">
          {subtext}
        </p>
      )}
    </Card>
  );
}

const NOTICE_STYLES = {
  info: {
    container: 'bg-brand-soft border-brand-border text-ink',
    iconClass: 'text-brand',
    Icon: Info,
  },
  warning: {
    container: 'bg-warn-bg border-warn-border text-warn-text',
    iconClass: 'text-warn-icon',
    Icon: AlertTriangle,
  },
  danger: {
    container: 'bg-danger-bg border-danger-border text-danger-text',
    iconClass: 'text-danger-icon',
    Icon: AlertCircle,
  },
  neutral: {
    container: 'bg-surface-subtle border-line text-ink-secondary',
    iconClass: 'text-brand',
    Icon: ShieldAlert,
  },
};

export function NoticeBanner({
  variant = 'info',
  title,
  children,
  className = '',
  role,
  icon: CustomIcon,
}) {
  const style = NOTICE_STYLES[variant] || NOTICE_STYLES.info;
  const Icon = CustomIcon || style.Icon;
  const resolvedRole = role || (variant === 'danger' ? 'alert' : undefined);

  return (
    <div
      role={resolvedRole}
      className={`rounded-2xl border p-4 flex items-start gap-3 text-sm leading-relaxed ${style.container} ${className}`}
    >
      <Icon className={`w-4 h-4 shrink-0 mt-1 ${style.iconClass}`} aria-hidden="true" />
      <div className="min-w-0 flex-1 space-y-1">
        {title && <p className="font-semibold text-sm leading-snug">{title}</p>}
        <div className="text-xs sm:text-[13px] leading-relaxed">{children}</div>
      </div>
    </div>
  );
}

export function ChartCard({
  title,
  subtitle,
  action,
  explanation,
  children,
  className = '',
}) {
  return (
    <Card className={`p-4 sm:p-6 flex flex-col min-w-0 ${className}`}>
      <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
        <div className="min-w-0">
          <h3 className="text-[15px] font-semibold text-ink leading-snug">{title}</h3>
          {subtitle && (
            <p className="text-xs text-ink-muted mt-1 leading-relaxed">{subtitle}</p>
          )}
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>

      <div className="w-full min-w-0">{children}</div>

      {explanation && (
        <p className="mt-3 pt-3 border-t border-line/70 text-xs text-ink-secondary leading-relaxed">
          {explanation}
        </p>
      )}
    </Card>
  );
}

export function ChartTooltip({ active, payload, label, labelFormatter, valueFormatter }) {
  if (!active || !payload?.length) return null;

  const formattedLabel =
    labelFormatter ? labelFormatter(label, payload) : label;

  return (
    <div className="rounded-xl border border-line-strong bg-surface px-3 py-2.5 shadow-md text-xs text-ink max-w-xs">
      {formattedLabel !== undefined && formattedLabel !== null && formattedLabel !== '' && (
        <p className="font-semibold text-ink mb-1.5 border-b border-line pb-1">
          {formattedLabel}
        </p>
      )}
      <div className="space-y-1 tabular-nums">
        {payload.map((entry, idx) => {
          const [displayVal, displayName] = valueFormatter
            ? valueFormatter(entry.value, entry.name, entry)
            : [entry.value, entry.name];
          return (
            <div key={`${entry.dataKey || entry.name}-${idx}`} className="flex items-start justify-between gap-3">
              <span className="inline-flex items-center gap-1.5 text-ink-secondary">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0 mt-0.5"
                  style={{ backgroundColor: entry.color || entry.payload?.fill || '#0F6B66' }}
                  aria-hidden="true"
                />
                <span>{displayName}</span>
              </span>
              <span className="font-semibold text-ink text-right">{displayVal}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function EmptyState({ icon: Icon, title, description, action, className = '' }) {
  return (
    <div
      className={`flex flex-col items-center justify-center text-center rounded-xl bg-surface-subtle border border-dashed border-line-strong px-5 py-10 ${className}`}
    >
      {Icon && (
        <div className="w-10 h-10 rounded-full bg-surface border border-line flex items-center justify-center mb-3">
          <Icon className="w-5 h-5 text-ink-muted" aria-hidden="true" />
        </div>
      )}
      <p className="text-sm font-semibold text-ink">{title}</p>
      {description && (
        <p className="text-xs text-ink-secondary mt-1.5 max-w-sm leading-relaxed">
          {description}
        </p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function LoadingSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading dashboard data"
      className="space-y-6"
    >
      <div className="rounded-2xl border border-brand-border bg-brand-soft px-4 py-3.5 text-sm text-ink flex items-start gap-3">
        <Info className="w-4 h-4 text-brand shrink-0 mt-0.5" aria-hidden="true" />
        <div>
          <p className="font-semibold text-sm leading-snug">
            Connecting to the backend server…
          </p>
          <p className="text-xs text-ink-secondary mt-0.5 leading-relaxed">
            On free hosting, the server sleeps when idle and may take about a minute to wake up on
            the first request.
          </p>
        </div>
      </div>

      <div className="space-y-6 animate-pulse">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-24 rounded-2xl bg-surface border border-line p-5">
              <div className="h-3 w-24 rounded bg-surface-subtle" />
              <div className="h-7 w-20 rounded bg-surface-subtle mt-3" />
            </div>
          ))}
        </div>
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7 h-96 rounded-2xl bg-surface border border-line" />
          <div className="lg:col-span-5 h-96 rounded-2xl bg-surface border border-line" />
        </div>
      </div>
    </div>
  );
}
