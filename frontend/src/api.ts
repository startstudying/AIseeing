import type { AnalyzeResponse, TwinResponse, WindowEvent } from './types'

const BASE = ''

export async function postAnalyze(windows: WindowEvent[]): Promise<AnalyzeResponse> {
  const res = await fetch(`${BASE}/agent/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ windows }),
  })
  if (!res.ok) throw new Error(`analyze failed: ${res.status}`)
  return res.json()
}

export async function postTwin(studentId: number, windows: WindowEvent[]): Promise<TwinResponse> {
  const res = await fetch(`${BASE}/agent/twin/${studentId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ windows }),
  })
  if (!res.ok) throw new Error(`twin failed: ${res.status}`)
  return res.json()
}

export async function fetchHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${BASE}/health`)
    return res.ok
  } catch {
    return false
  }
}
