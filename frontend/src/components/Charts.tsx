import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import type { AttentionPoint } from '../types'

const STATE_COLORS: Record<string, string> = {
  active_engaged: '#10b981',
  passive_engaged: '#3b82f6',
  suspected_distracted: '#f59e0b',
  suspected_fatigued: '#ef4444',
}

function fmt(t: number): string {
  const m = Math.floor(t / 60)
  const s = t % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function AttentionCurve({ curve }: { curve: AttentionPoint[] }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current) return
    const chart = echarts.init(ref.current)
    chart.setOption({
      tooltip: { trigger: 'axis' },
      legend: { data: ['主动参与', '分心', '疲劳'], top: 0 },
      grid: { left: 40, right: 20, top: 40, bottom: 30 },
      xAxis: {
        type: 'category',
        data: curve.map((p) => fmt(p.window_start)),
        axisLabel: { fontSize: 10 },
      },
      yAxis: { type: 'value', max: 1, axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` } },
      series: [
        { name: '主动参与', type: 'line', smooth: true, areaStyle: { opacity: 0.2 }, itemStyle: { color: STATE_COLORS.active_engaged }, data: curve.map((p) => p.engaged_ratio) },
        { name: '分心', type: 'line', smooth: true, itemStyle: { color: STATE_COLORS.suspected_distracted }, data: curve.map((p) => p.distracted_ratio) },
        { name: '疲劳', type: 'line', smooth: true, itemStyle: { color: STATE_COLORS.suspected_fatigued }, data: curve.map((p) => p.fatigued_ratio) },
      ],
    })
    const handle = () => chart.resize()
    window.addEventListener('resize', handle)
    return () => {
      window.removeEventListener('resize', handle)
      chart.dispose()
    }
  }, [curve])
  return <div ref={ref} className="h-72 w-full" />
}

export function StateDistribution({ dist }: { dist: Record<string, number> }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current) return
    const chart = echarts.init(ref.current)
    const entries = Object.entries(dist)
    chart.setOption({
      tooltip: { trigger: 'item', formatter: '{b}: {d}%' },
      legend: { bottom: 0, type: 'scroll' },
      series: [
        {
          type: 'pie',
          radius: ['40%', '70%'],
          top: -20,
          data: entries.map(([name, value]) => ({
            name,
            value: Number((value * 100).toFixed(1)),
            itemStyle: { color: STATE_COLORS[name] ?? '#94a3b8' },
          })),
        },
      ],
    })
    const handle = () => chart.resize()
    window.addEventListener('resize', handle)
    return () => {
      window.removeEventListener('resize', handle)
      chart.dispose()
    }
  }, [dist])
  return <div ref={ref} className="h-72 w-full" />
}
