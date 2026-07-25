import type { Suggestion } from '../types'

const LEVEL_COLORS: Record<string, string> = {
  active_engaged: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  passive_engaged: 'bg-blue-50 text-blue-700 border-blue-200',
  suspected_distracted: 'bg-amber-50 text-amber-700 border-amber-200',
  suspected_fatigued: 'bg-red-50 text-red-700 border-red-200',
}

export function SuggestionPanel({ suggestions }: { suggestions: Suggestion[] }) {
  if (suggestions.length === 0) {
    return <p className="text-sm text-slate-500">暂无教学建议</p>
  }
  return (
    <div className="space-y-3">
      {suggestions.map((s, i) => {
        const needsAttention = s.target_students.length > 0
        const cls = LEVEL_COLORS[s.class_level_signal] ?? 'bg-slate-50 text-slate-700 border-slate-200'
        return (
          <div key={i} className={`rounded-lg border p-4 ${cls}`}>
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs">{s.timestamp}</span>
              <span className="text-xs opacity-70">主状态: {s.class_level_signal}</span>
            </div>
            <ul className="mt-2 space-y-1">
              {s.suggestions.map((tip, j) => (
                <li key={j} className="text-sm">
                  {needsAttention ? '▶ ' : '· '}
                  {tip}
                </li>
              ))}
            </ul>
            {s.target_students.length > 0 && (
              <p className="mt-2 text-xs">
                需关注学生: {s.target_students.join(', ')}
              </p>
            )}
            <p className="mt-2 border-t border-current/10 pt-2 text-xs opacity-80">
              <span className="font-semibold">依据: </span>{s.rationale}
            </p>
          </div>
        )
      })}
    </div>
  )
}
