import type { Grid } from '../types'

function tileStyle(v: number): React.CSSProperties {
  if (!v) return {}
  const t = Math.min((Math.log2(v) - 1) / 10, 1)
  const light = 90 - 62 * t // pale -> deep, one teal hue
  return {
    background: `hsl(168 ${24 + 22 * t}% ${light}%)`,
    color: light > 58 ? '#2b3a37' : '#ffffff',
    fontSize: v >= 1000 ? 'calc(var(--cell) * 0.28)' : v >= 100 ? 'calc(var(--cell) * 0.34)' : undefined,
  }
}

interface Props {
  board: Grid
  spawn?: [number, number] | null
  animKey?: number // changes each move so the spawn animation replays
  overlay?: React.ReactNode
}

export default function Board({ board, spawn, animKey = 0, overlay }: Props) {
  return (
    <div className="board">
      {board.flat().map((v, i) => {
        const isSpawn = !!spawn && spawn[0] * 4 + spawn[1] === i
        return (
          <div
            key={isSpawn ? `spawn-${animKey}-${i}` : i}
            className={`tile${isSpawn ? ' spawn' : ''}`}
            style={tileStyle(v)}
          >
            {v || ''}
          </div>
        )
      })}
      {overlay}
    </div>
  )
}
