export interface OverviewData {
  source: string;
  date_range: string;
  trading_days: number;
  current_regime: number;
  current_regime_label: string;
  current_probs: Record<string, number>;
  vol_forecast_5d: {
    ensemble_vol_pct: number;
    lower_90_pct: number;
    upper_90_pct: number;
    har_vol_pct: number;
    garch_vol_pct: number;
    gbm_vol_pct: number;
  };
  conformal_coverage_pct: number;
  regime_quant_sharpe: number;
  benchmark_6040_sharpe: number;
  regime_quant_max_dd_pct: number;
  benchmark_6040_max_dd_pct: number;
  cvar_99_1d_pct: number;
  total_anomalies: number;
  current_weights: Record<string, number>;
}

export interface DataQualityData {
  source: string;
  raw_rows: number;
  clean_rows: number;
  start_date: string;
  end_date: string;
  tickers: string[];
  duplicate_dates_removed: number;
  invalid_prices_sanitized: number;
  missing_values_before: Record<string, number>;
  missing_values_after: Record<string, number>;
  imputed_cells_ffill: number;
  outlier_ticks_flagged: number;
  outlier_examples: {
    date: string;
    ticker: string;
    daily_return_pct: number;
    modified_z: number;
    classification: string;
  }[];
  asset_diagnostics: {
    ticker: string;
    name: string;
    asset_class: string;
    ann_return_pct: number;
    ann_vol_pct: number;
    skewness: number;
    excess_kurtosis: number;
    jarque_bera_p: number;
    fat_tailed: boolean;
    max_drawdown_pct: number;
    last_price: number;
  }[];
  cleaning_steps: string[];
}

export interface RegimeData {
  current_regime: number;
  current_regime_label: string;
  current_probs: Record<string, number>;
  log_likelihood: number;
  transition_matrix: number[][];
  regime_labels: string[];
  regime_stats: {
    regime_id: number;
    label: string;
    color: string;
    days: number;
    pct_time: number;
    ann_spy_return_pct: number;
    ann_spy_vol_pct: number;
    avg_drawdown_pct: number;
    expected_duration_days: number;
  }[];
  series: {
    date: string;
    spy_price: number;
    rv_21d_pct: number;
    regime: number;
    regime_label: string;
    p_calm: number;
    p_stress: number;
    p_crisis: number;
  }[];
}

export interface VolatilityData {
  latest_forecast: {
    ensemble_vol_pct: number;
    lower_90_pct: number;
    upper_90_pct: number;
    har_vol_pct: number;
    garch_vol_pct: number;
    gbm_vol_pct: number;
  };
  metrics: {
    oos_samples: number;
    target_coverage_pct: number;
    empirical_coverage_pct: number;
    avg_interval_width_pct: number;
    models: Record<
      string,
      { rmse_pct: number; mae_pct: number; qlike: number; r2: number }
    >;
  };
  garch_params: {
    omega: number;
    alpha: number;
    beta: number;
    persistence: number;
  };
  feature_importance: { feature: string; importance_pct: number }[];
  series: {
    date: string;
    actual_pct: number;
    ensemble_pct: number;
    har_pct: number;
    garch_pct: number;
    gbm_pct: number;
    lower_90_pct: number;
    upper_90_pct: number;
  }[];
}

export interface BacktestData {
  params: {
    lookback_days: number;
    rebalance_freq: number;
    tx_cost_bps: number;
  };
  summary: Record<
    string,
    {
      total_return_pct: number;
      cagr_pct: number;
      ann_vol_pct: number;
      sharpe: number;
      sortino: number;
      max_drawdown_pct: number;
      calmar: number;
      annual_turnover_pct: number;
    }
  >;
  current_weights: Record<string, number>;
  curves: {
    date: string;
    regime_quant: number;
    equal_weight: number;
    static_60_40: number;
  }[];
  weight_history: Record<string, string | number>[];
  tickers: string[];
}

export interface RiskStressData {
  risk: {
    portfolio_value: number;
    horizon_days: number;
    metrics: Record<
      string,
      Record<
        string,
        { var_pct: number; cvar_pct: number; var_usd: number; cvar_usd: number }
      >
    >;
    mc_distribution: { bin_pct: number; count: number }[];
  };
  stress_scenarios: {
    id: string;
    name: string;
    description: string;
    regime_quant_pnl_pct: number;
    regime_quant_pnl_usd: number;
    benchmark_60_40_pnl_pct: number;
    benchmark_60_40_pnl_usd: number;
    drawdown_protection_pct: number;
    shocks: Record<string, number>;
  }[];
  current_weights: Record<string, number>;
}

export interface SurveillanceData {
  total_anomalies: number;
  anomaly_rate_pct: number;
  mahalanobis_threshold: number;
  alerts: {
    date: string;
    severity: string;
    mahalanobis_distance: number;
    isolation_score: number;
    primary_driver: string;
    driver_return_pct: number;
    summary: string;
  }[];
  recent_scores: {
    date: string;
    mahalanobis: number;
    threshold: number;
    is_anomaly: boolean;
  }[];
}

export interface LiveTick {
  timestamp: string;
  tick: number;
  prices: Record<string, number>;
  returns_pct: Record<string, number>;
  regime_id: number;
  regime_label: string;
  regime_probs: Record<string, number>;
  surveillance: {
    mahalanobis: number;
    threshold: number;
    isolation_score: number;
    is_anomaly: boolean;
    severity: string;
    primary_driver: string;
  };
}
