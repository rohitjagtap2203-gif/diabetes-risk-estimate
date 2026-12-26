import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import PredictionForm from '../components/PredictionForm';
import App from '../App';

const MOCK_METADATA = {
  model_name: 'LogisticRegression__8_with_preg__none',
  threshold: 0.360091,
  features: [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age',
  ],
  training_feature_ranges: {
    Pregnancies: { min: 0, max: 17, median: 3 },
    Glucose: { min: 56, max: 199, median: 117 },
    BloodPressure: { min: 24, max: 122, median: 72 },
    SkinThickness: { min: 7, max: 99, median: 29 },
    Insulin: { min: 15, max: 744, median: 125 },
    BMI: { min: 18.2, max: 67.1, median: 32.4 },
    DiabetesPedigreeFunction: { min: 0.084, max: 2.329, median: 0.3825 },
    Age: { min: 21, max: 81, median: 29 },
  },
  feature_metadata: {
    Pregnancies: { label: 'Pregnancies', unit: 'count', input_type: 'int', description: 'Count' },
    Glucose: { label: 'Glucose (2-hr OGTT)', unit: 'mg/dL', input_type: 'float', description: '2-hr OGTT' },
    BloodPressure: { label: 'Blood Pressure (Diastolic)', unit: 'mm Hg', input_type: 'float', description: 'BP' },
    SkinThickness: { label: 'Skin Thickness (Triceps)', unit: 'mm', input_type: 'float', description: 'Skin' },
    Insulin: { label: 'Insulin (2-hr OGTT)', unit: 'µU/mL', input_type: 'float', description: '2-hr OGTT' },
    BMI: { label: 'BMI', unit: 'kg/m²', input_type: 'float', description: 'BMI' },
    DiabetesPedigreeFunction: { label: 'Diabetes Pedigree Function', unit: 'score', input_type: 'float', description: 'DPF' },
    Age: { label: 'Age', unit: 'years', input_type: 'int', description: 'Age' },
  },
  post_test_amendment: {
    amended: true,
    caveat: 'IMPORTANT: Post-test amendment caveat shown on Prediction tab.',
  },
};

beforeEach(() => {
  vi.restoreAllMocks();
});

describe('PredictionForm', () => {
  it('submits null for blank optional fields, renders imputed values, lower-estimate caveat, and clears result on edit', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        model_name: 'LogisticRegression__8_with_preg__none',
        prediction: 0,
        risk_label: 'Lower 5-Year Risk Estimate',
        probability: 0.1976,
        probability_pct: 19.76,
        threshold: 0.360091,
        imputed_features: [
          { feature: 'Glucose', label: 'Glucose (2-hr OGTT)', reason: 'left blank', imputed_value: 117.0, unit: 'mg/dL' },
          { feature: 'Insulin', label: 'Insulin (2-hr OGTT)', reason: 'left blank', imputed_value: 125.0, unit: 'µU/mL' },
        ],
        out_of_range_features: [],
        warnings: [
          {
            code: 'missing_glucose',
            severity: 'high',
            feature: 'Glucose',
            message: 'Glucose (2-hr OGTT) was left blank/missing; this estimate is much less reliable.',
          },
        ],
        estimate_statement: 'Educational estimate of diabetes onset within 5 years in this study population.',
        population_note: 'Training data covers only Pima women aged 21–81.',
        ogtt_note: '2-hour OGTT values.',
        disclaimer: 'Educational risk estimate only.',
        post_test_amendment_note: null,
        input_used: {},
      }),
    });

    render(<PredictionForm metadata={MOCK_METADATA} />);

    // Post-test amendment notice visible even before submitting
    expect(screen.getByText(/Post-Test Amendment Notice/i)).toBeInTheDocument();

    // Example values group and buttons
    expect(screen.getByText(/Example values:/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Missing labs example/i }));
    // Inline warning appears immediately before submission
    expect(screen.getByText(/Missing Glucose makes the estimate much less reliable/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Calculate 5-Year Educational Risk Estimate/i }));

    await waitFor(() => {
      expect(screen.getByText('19.8%')).toBeInTheDocument();
    });

    const sentBody = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(sentBody.Glucose).toBeNull();
    expect(sentBody.Insulin).toBeNull();
    expect(sentBody.BloodPressure).toBeNull();
    expect(sentBody.SkinThickness).toBeNull();
    expect(sentBody.BMI).toBeNull();

    expect(screen.getByText(/below the 36\.0% study threshold/i)).toBeInTheDocument();
    expect(
      screen.getByText(/does not rule out diabetes, and this model misses some cases/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Imputed Missing Inputs \(2\)/i)).toBeInTheDocument();
    expect(screen.getByText(/this estimate is much less reliable/i)).toBeInTheDocument();

    // Editing an input clears the stale result immediately
    const ageInput = screen.getByLabelText(/Age/i);
    await user.type(ageInput, '0');
    expect(screen.queryByText('19.8%')).not.toBeInTheDocument();
    expect(screen.getByText(/No estimate calculated yet/i)).toBeInTheDocument();
  });

  it('displays out-of-training-range warning for Age below 21', async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        model_name: 'LogisticRegression__8_with_preg__none',
        prediction: 0,
        risk_label: 'Lower 5-Year Risk Estimate',
        probability: 0.065,
        probability_pct: 6.5,
        threshold: 0.360091,
        imputed_features: [],
        out_of_range_features: ['Age'],
        warnings: [
          {
            code: 'out_of_range_age',
            severity: 'medium',
            feature: 'Age',
            message: 'Age (18 yrs) is below the training cohort minimum (21 yrs).',
          },
        ],
        estimate_statement: 'Educational estimate of diabetes onset within 5 years.',
        population_note: 'Only adult Pima women aged 21–81.',
        ogtt_note: '2-hour OGTT values.',
        disclaimer: 'Not a medical diagnosis.',
        post_test_amendment_note: null,
        input_used: {},
      }),
    });

    render(<PredictionForm metadata={MOCK_METADATA} />);
    await user.click(screen.getByRole('button', { name: /Age under 21 example/i }));

    expect(screen.getByText(/Outside training range/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Calculate 5-Year Educational Risk Estimate/i }));

    await waitFor(() => {
      expect(screen.getByText(/below the training cohort minimum/i)).toBeInTheDocument();
    });
  });

  it('shows validation error when a required field is left blank', async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.spyOn(globalThis, 'fetch');

    render(<PredictionForm metadata={MOCK_METADATA} />);
    const ageInput = screen.getByLabelText(/Age/i);
    await user.clear(ageInput);
    await user.click(screen.getByRole('button', { name: /Calculate 5-Year Educational Risk Estimate/i }));

    expect(await screen.findByText(/This field is required\./i)).toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('shows backend 422 field validation errors clearly', async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce({
      ok: false,
      status: 422,
      json: async () => ({
        error: 'Validation failed',
        detail: 'Please correct the highlighted input fields and try again.',
        fields: [
          {
            field: 'Glucose',
            message: 'Glucose must be at least 20 (or leave blank/null to impute with training median).',
            type: 'value_error',
          },
        ],
      }),
    });

    render(<PredictionForm metadata={MOCK_METADATA} />);
    const glucInput = screen.getByLabelText(/Glucose \(2-hr OGTT\)/i);
    await user.clear(glucInput);
    await user.type(glucInput, '10');
    await user.click(screen.getByRole('button', { name: /Calculate 5-Year Educational Risk Estimate/i }));

    expect(await screen.findByText(/Glucose must be at least 20/i)).toBeInTheDocument();
    expect(screen.getByText(/Please correct the highlighted input fields/i)).toBeInTheDocument();
  });
});

describe('App shell', () => {
  it('shows waking-up notice while loading and retries cleanly after error', async () => {
    const user = userEvent.setup();
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new Error('Network down'))
      .mockRejectedValueOnce(new Error('Network down'))
      .mockRejectedValueOnce(new Error('Network down'))
      .mockRejectedValueOnce(new Error('Network down'))
      .mockImplementation((url) => {
        if (String(url).includes('/metadata')) {
          return Promise.resolve({ ok: true, json: async () => MOCK_METADATA });
        }
        return Promise.resolve({ ok: true, json: async () => null });
      });

    render(<App />);

    expect(
      screen.getByText(/may take about a minute to wake up/i)
    ).toBeInTheDocument();

    expect(await screen.findByText(/Backend Connection Error/i)).toBeInTheDocument();
    expect(screen.getByText(/Network down/i)).toBeInTheDocument();
    expect(screen.getByText(/uvicorn backend\.main:app --reload --port 8000/i)).toBeInTheDocument();
    expect(screen.queryByText(/app\.py/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/diabetes\.csv/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Retry connection/i }));
    expect(await screen.findByRole('tab', { name: /5-Year Risk Estimate/i })).toBeInTheDocument();
    expect(await screen.findByText(/Enter Study Measurements/i)).toBeInTheDocument();
    expect(fetchSpy.mock.calls.length).toBeGreaterThanOrEqual(8);
  });

  it('supports keyboard arrow navigation between tabs', async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, 'fetch').mockImplementation((url) => {
      if (String(url).includes('/metadata')) {
        return Promise.resolve({ ok: true, json: async () => MOCK_METADATA });
      }
      return Promise.resolve({ ok: true, json: async () => null });
    });

    render(<App />);
    const predictTab = await screen.findByRole('tab', { name: /5-Year Risk Estimate/i });
    predictTab.focus();
    await user.keyboard('{ArrowRight}');

    const perfTab = screen.getByRole('tab', { name: /Model Performance/i });
    expect(perfTab).toHaveAttribute('aria-selected', 'true');
    expect(perfTab).toHaveFocus();
  });
});
