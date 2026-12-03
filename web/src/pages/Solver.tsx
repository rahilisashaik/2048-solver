import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import Board from '../components/Board'
import { ACTIONS, ARROW } from '../types'
import type { Action, AgentName, GameState, Grid, StepResult } from '../types'

const EMPTY: Grid = Array.from({ length: 4 }, () => Array(4).fill(0))
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms))
const msPerMove = (speed: number) => 1100 - speed * 100 // speed 1..10 -> 1000..100 ms

export default function Solver() {
  const [agent, setAgent] = useState<AgentName>('dqn')
  const [checkpoints, setCheckpoints] = useState<string[]>([])
  const [checkpoint, setCheckpoint] = useState('')
  const [seed, setSeed] = useState('')
  const [game, setGame] = useState<GameState | null>(null)
  const [board, setBoard] = useState<Grid>(EMPTY)
  const [spawn, setSpawn] = useState<[number, number] | null>(null)
  const [animKey, setAnimKey] = useState(0)
  const [decision, setDecision] = useState<StepResult | null>(null)
  const [history, setHistory] = useState<Action[]>([])
  const [playing, setPlaying] = useState(false)
  const [busy, setBusy] = useState(false)
  const [speed, setSpeed] = useState(6)
  const [error, setError] = useState<string | null>(null)

  // Refs hold what the async play loop must read fresh (state would be stale in its closure).
  const playingRef = useRef(false)
  const busyRef = useRef(false)
  const genRef = useRef(0) // bumped on every new game so in-flight steps from the old game are dropped
  const speedRef = useRef(speed)
  useEffect(() => { speedRef.current = speed }, [speed])

  const startGame = useCallback(async (a: AgentName, cp: string, seedText: string) => {
    genRef.current++
    playingRef.current = false
    busyRef.current = false
    setPlaying(false)
    setBusy(false)
    setError(null)
    try {
      const g = await api.newGame(a, a === 'dqn' ? cp : null, seedText === '' ? null : parseInt(seedText, 10))
      setGame(g)
      setBoard(g.board)
      setSpawn(null)
      setDecision(null)
      setHistory([])
    } catch (e) {
      setGame(null)
      setError((e as Error).message)
    }
  }, [])

  useEffect(() => {
    api.checkpoints().then(cps => {
      setCheckpoints(cps)
      const cp = cps.includes('dqn.pt') ? 'dqn.pt' : (cps[0] ?? '')
      const a: AgentName = cps.length ? 'dqn' : 'random'
      setCheckpoint(cp)
      setAgent(a)
      startGame(a, cp, '')
    }).catch(e => setError(e.message))
  }, [startGame])

  const stepOnce = useCallback(async (): Promise<boolean> => {
    if (busyRef.current) return false
    busyRef.current = true
    setBusy(true)
    const gen = genRef.current
    try {
      const s = await api.step()
      if (gen !== genRef.current) return false
      // Phase 1: the decision, shown on the board it was made on.
      setBoard(s.before)
      setSpawn(null)
      setDecision(s)
      await sleep(msPerMove(speedRef.current) * 0.5)
      if (gen !== genRef.current) return false
      // Phase 2: the result, with the newly spawned tile highlighted.
      setBoard(s.after)
      setSpawn(s.spawn)
      setAnimKey(k => k + 1)
      setGame(s)
      setHistory(h => [...h.slice(-17), s.action])
      await sleep(msPerMove(speedRef.current) * 0.5)
      return !s.done
    } catch (e) {
      setError((e as Error).message)
      return false
    } finally {
      if (gen === genRef.current) { busyRef.current = false; setBusy(false) }
    }
  }, [])

  const play = useCallback(async () => {
    if (playingRef.current) return
    const gen = genRef.current
    playingRef.current = true
    setPlaying(true)
    while (playingRef.current && gen === genRef.current) {
      if (!(await stepOnce())) break
    }
    if (gen === genRef.current) { playingRef.current = false; setPlaying(false) }
  }, [stepOnce])

  const pause = () => { playingRef.current = false; setPlaying(false) }
  const togglePlay = useCallback(() => { playingRef.current ? pause() : play() }, [play])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && ['INPUT', 'SELECT', 'BUTTON'].includes(e.target.tagName)) return
      if (!game || game.done) return
      if (e.key === ' ') { e.preventDefault(); togglePlay() }
      if (e.key === 'ArrowRight' && !playingRef.current) { e.preventDefault(); stepOnce() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [game, togglePlay, stepOnce])

  const q = decision?.q_values ?? null
  const validQ = q && decision ? q.filter((_, i) => decision.valid_actions.includes(ACTIONS[i])) : []
  const lo = Math.min(...validQ)
  const span = Math.max(...validQ) - lo || 1

  return (
    <div className="solver">
      <div className="solver-main">
        <Board
          board={board}
          spawn={spawn}
          animKey={animKey}
          overlay={game?.done && (
            <div className="overlay">
              <strong>Game over</strong>
              <span>score {game.score} · max tile {game.max_tile}</span>
            </div>
          )}
        />
        <div className="stats">
          <div className="stat"><span>Score</span><b>{game?.score ?? 0}</b></div>
          <div className="stat"><span>Moves</span><b>{game?.moves ?? 0}</b></div>
          <div className="stat"><span>Max tile</span><b>{game?.max_tile ?? 0}</b></div>
        </div>
        {error && <div className="notice error">{error}</div>}
        {!game && !error && <div className="notice">Starting game…</div>}
      </div>

      <div className="solver-side">
        <section className="panel">
          <h3>Playback</h3>
          <div className="row2">
            <button
              className="btn primary"
              disabled={!game || game.done || (busy && !playing)}
              onClick={togglePlay}
            >
              {playing ? 'Pause' : 'Play'}
            </button>
            <button className="btn" disabled={!game || game.done || playing || busy} onClick={() => stepOnce()}>Step</button>
          </div>
          <label className="slider">Speed
            <input type="range" min={1} max={10} value={speed} onChange={e => setSpeed(Number(e.target.value))} />
          </label>
          <p className="hint"><kbd>Space</kbd> play / pause · <kbd>→</kbd> step</p>
        </section>

        <section className="panel">
          <h3>{q ? 'Q value per action' : 'Decision'}</h3>
          {!decision ? (
            <p className="muted">Press Play or Step to see the agent decide.</p>
          ) : (
            <div className="bars">
              {ACTIONS.map((a, i) => {
                const valid = decision.valid_actions.includes(a)
                const pct = q && valid ? 8 + (92 * (q[i] - lo)) / span : 0
                return (
                  <div key={a} className={`bar-row${q ? '' : ' no-q'}${a === decision.action ? ' chosen' : ''}${valid ? '' : ' invalid'}`}>
                    <span className="bar-label">{ARROW[a]} {a}</span>
                    {q && <div className="bar"><div style={{ width: `${pct}%` }} /></div>}
                    <span className="bar-num">{!valid ? 'invalid' : q ? q[i].toFixed(2) : ''}</span>
                  </div>
                )
              })}
              <p className="chose">
                Chose <b>{decision.action}</b>{decision.reward > 0 && <span className="reward"> +{decision.reward}</span>}
              </p>
            </div>
          )}
        </section>

        <section className="panel">
          <h3>Game</h3>
          <div className="seg">
            {(['dqn', 'random'] as AgentName[]).map(a => (
              <button
                key={a}
                className={agent === a ? 'on' : ''}
                disabled={a === 'dqn' && !checkpoints.length}
                onClick={() => setAgent(a)}
              >
                {a === 'dqn' ? 'DQN' : 'Random'}
              </button>
            ))}
          </div>
          <div className="fields">
            {agent === 'dqn' && (
              <label>Checkpoint
                <select value={checkpoint} onChange={e => setCheckpoint(e.target.value)}>
                  {checkpoints.map(c => <option key={c}>{c}</option>)}
                </select>
              </label>
            )}
            <label>Seed
              <input type="number" placeholder="random" value={seed} onChange={e => setSeed(e.target.value)} />
            </label>
          </div>
          <button className="btn primary wide" onClick={() => startGame(agent, checkpoint, seed)}>New game</button>
        </section>

        {history.length > 0 && (
          <section className="panel">
            <h3>Recent moves</h3>
            <div className="chips">
              {history.map((a, n) => <span key={n} className="chip">{ARROW[a]}</span>)}
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
