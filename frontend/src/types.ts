export interface WindowEvent {
  student_id: number;
  window_start: number;
  window_end: number;
  state: string;
  confidence: number;
  evidence: Record<string, unknown>;
  prediction?: Record<string, unknown>;
}

export interface Suggestion {
  timestamp: string;
  class_level_signal: string;
  suggestions: string[];
  target_students: number[];
  rationale: string;
}

export interface AttentionPoint {
  window_start: number;
  window_end: number;
  engaged_ratio: number;
  distracted_ratio: number;
  fatigued_ratio: number;
  dominant_state: string;
}

export interface AnalyzeResponse {
  total_windows: number;
  total_students: number;
  overall_state_distribution: Record<string, number>;
  attention_curve: AttentionPoint[];
  top_suggestions: Suggestion[];
  at_risk_students: number[];
  summary: string;
}

export interface TwinResponse {
  student_id: number;
  attention_pattern: Record<string, number>;
  participation_level: string;
  fatigue_curve: { window_start: number; window_end: number; state: string; trend: string }[];
  behavior_transition: Record<string, Record<string, number>>;
  dominant_state: string;
  total_windows: number;
}
