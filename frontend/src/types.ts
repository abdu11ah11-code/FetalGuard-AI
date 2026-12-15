export type ClassName = 'Normal' | 'Suspect' | 'Pathological'
export type Priority = 'Urgent review' | 'Review' | 'Routine'
export type Probabilities = Record<ClassName, number>
export type Features = Record<string, number>

export interface FeatureMeta {
  key: string
  name: string
  unit: string
  group: string
  min: number
  max: number
  median: number
  mean: number
  p05: number
  p95: number
}

export interface Meta {
  model: string
  classes: ClassName[]
  disclaimer: string
  trained_at: string
  features: FeatureMeta[]
}

export interface Contribution {
  feature: string
  value: number
  shap: Probabilities
  impact: number
}

export interface Explanation {
  explained_class: ClassName
  space: string
  base_value: Probabilities
  contributions: Contribution[]
}

export interface Assessment {
  id: number | null
  record_id: string
  created_at: string
  source: 'manual' | 'sample' | 'csv'
  batch_id: string | null
  features: Features
  predicted_class: ClassName
  probabilities: Probabilities
  review_priority: Priority
  priority_reason: string
  reference_label: ClassName | null
  agrees_with_reference: boolean | null
  model_name: string
  notes: string | null
}

export interface AssessmentDetail extends Assessment {
  explanation: Explanation | null
  model_comparison: Record<string, Probabilities> | null
}

export interface Overview {
  assessments: {
    total: number
    by_class: Record<ClassName, number>
    by_priority: Record<Priority, number>
    flagged: number
    by_day: Array<{ day: string } & Record<ClassName, number>>
    reference_checked: number
    reference_agreement: number | null
  }
  dataset: { total: number; raw_total: number; by_class: Record<ClassName, number> }
  model: { name: string; accuracy: number; macro_f1: number; pathological_recall: number; pathological_precision: number }
  recent: Assessment[]
  flagged: Assessment[]
}

export interface ClassStats { mean: number; median: number; std: number; q1: number; q3: number; min: number; max: number; p05: number; p95: number }
export interface DatasetAnalytics {
  class_counts: Record<ClassName, number>
  features: Record<string, {
    name: string; unit: string; group: string; discrete: boolean; corr_with_label: number
    histogram: Array<{ x0: number; x1: number } & Record<ClassName, number>>
    per_class: Record<ClassName, ClassStats>
  }>
  scatter: Array<{ LB: number; ASTV: number; ALTV: number; MSTV: number; label: ClassName }>
}

export interface CvStat { mean: number; std: number }
export type CvBlock = Record<'macro_f1' | 'accuracy' | 'macro_precision' | 'macro_recall' | 'pathological_recall', CvStat>
export interface HoldoutMetrics {
  accuracy: number; balanced_accuracy: number; macro_f1: number; weighted_f1: number
  macro_precision: number; macro_recall: number; pathological_recall: number; pathological_precision: number
  confusion_matrix: number[][]
  per_class: Record<ClassName, { precision: number; recall: number; f1: number; support: number }>
  roc_auc_ovr?: number; log_loss?: number; brier?: number; ece?: number
}
export interface CalBin { lo: number; hi: number; count: number; confidence: number; accuracy: number }
export interface ModelReport {
  created_at: string
  best_model: string
  classes: ClassName[]
  split: { train: number; holdout: number; total: number; train_class_counts: Record<ClassName, number>; holdout_class_counts: Record<ClassName, number> }
  baseline: HoldoutMetrics
  experiments: Array<{ model: string; strategy: string; strategy_label: string; cv: CvBlock }>
  tuning: Record<string, { strategy: string; strategy_label: string; best_params: Record<string, unknown>; cv: CvBlock; untuned_cv_macro_f1: number; kept_default: boolean; search_iterations: number }>
  holdout: Record<string, HoldoutMetrics>
  balancing_holdout: { model: string; results: Record<string, { accuracy: number; macro_f1: number; pathological_recall: number; pathological_precision: number; confusion_matrix: number[][] }> }
  calibration: {
    uncalibrated: { brier: number; ece: number; log_loss: number; bins: CalBin[] }
    isotonic: { brier: number; ece: number; log_loss: number; macro_f1: number; bins: CalBin[] }
  }
  errors: { count: number; by_pair: Record<string, number>; records: Array<{ id: string; true: ClassName; predicted: ClassName; confidence: number; probabilities: number[]; LB: number; ASTV: number; ALTV: number; DP: number }> }
  train_seconds: number
}

export interface GlobalShap {
  model: string
  space: string
  n: number
  features: Array<{ feature: string; overall: number } & Record<ClassName, number>>
  pathological_points: Array<{ feature: string; shap: number; norm_value: number }>
}

export interface SampleRow { record_id: string; label: ClassName; LB: number; ASTV: number; ALTV: number; AC: number; DP: number }
export interface Sample { record_id: string; reference_label: ClassName; features: Features }

export interface BatchResult {
  batch_id: string
  filename: string
  count: number
  class_counts: Record<ClassName, number>
  flagged: number
  agreement: number | null
  rows: Array<{ row: number; id: number | null; record_id: string; predicted_class: ClassName; probabilities: Probabilities; review_priority: Priority; reference_label: ClassName | null }>
}
