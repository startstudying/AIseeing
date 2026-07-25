import { useEffect, useState } from 'react'
import { postAnalyze, fetchHealth } from './api'
import type { AnalyzeResponse, WindowEvent } from './types'
import { AttentionCurve, StateDistribution } from './components/Charts'
import { SuggestionPanel } from './components/SuggestionPanel'

const DEMO_URL = '/agent_fuse_input.json'

export default function App() {
  const [windows, setWindows] = useState<WindowEvent[]>([])
  const [report, setReport] = useState<AnalyzeResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [backend, setBackend] = useState<boolean | null>(null)

  useEffect(() => {
    fetchHealth().then(setBackend)
    fetch(DEMO_URL)
      .then((r) => r.json())
      .then((d) => setWindows(d.windows ?? []))
      .catch(() => setError('未加载到演示数据'))
  }, [])

  const analyze = async (wins: WindowEvent[]) => {
    if (wins.length === 0) {
      setError('没有可分析的窗口数据')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const r = await postAnalyze(wins)
      setReport(r)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const onUpload = (file: File) => {
    const reader = new FileReader()
    reader.onload = () => {
      try {
        const d = JSON.parse(String(reader.result))
        setWindows(d.windows ?? [])
        setReport(null)
      } catch {
        setError('JSON 解析失败')
      }
    }
    reader.readAsText(file)
  }

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-xl font-bold text-slate-800">AIseeing 教师驾驶舱</h1>
            <p className="text-xs text-slate-500">可解释课堂学习状态分析 · 不进行学生评分</p>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className={`flex items-center gap-1 ${backend ? 'text-emerald-600' : 'text-slate-400'}`}>
              <span className={`h-2 w-2 rounded-full ${backend ? 'bg-emerald-500' : 'bg-slate-300'}`} />
              后端 {backend ? '在线' : '离线'}
            </span>
            <label className="cursor-pointer rounded border border-slate-300 px-3 py-1 text-slate-600 hover:bg-slate-50">
              上传 fuse JSON
              <input
                type="file"
                accept="application/json"
                className="hidden"
                onChange={(e) => e.target.files?.[0] && onUpload(e.target.files[0])}
              />
            </label>
            <button
              onClick={() => analyze(windows)}
              disabled={loading || windows.length === 0}
              className="rounded bg-slate-800 px-4 py-1 text-white disabled:opacity-40"
            >
              {loading ? '分析中…' : '开始分析'}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {error && (
          <div className="mb-4 rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">
            {error}
          </div>
        )}

        {!report && !error && (
          <p className="text-sm text-slate-500">
            已加载 {windows.length} 个窗口数据。点击"开始分析"生成课堂报告。
          </p>
        )}

        {report && (
          <div className="space-y-6">
            <div className="rounded-lg border bg-white p-4">
              <p className="text-sm text-slate-700">{report.summary}</p>
              <div className="mt-2 flex gap-6 text-xs text-slate-500">
                <span>时间窗数: {report.total_windows}</span>
                <span>学生数: {report.total_students}</span>
                <span className="text-amber-600">需关注学生: {report.at_risk_students.length}</span>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <Card title="课堂注意力曲线">
                <AttentionCurve curve={report.attention_curve} />
              </Card>
              <Card title="全程状态分布">
                <StateDistribution dist={report.overall_state_distribution} />
              </Card>
            </div>

            <Card title="AI 教学建议(可解释)">
              <SuggestionPanel suggestions={report.top_suggestions} />
            </Card>
          </div>
        )}
      </main>
    </div>
  )
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border bg-white p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-700">{title}</h2>
      {children}
    </div>
  )
}
