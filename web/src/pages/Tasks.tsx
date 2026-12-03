import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import Board from '../components/Board'
import { ACTIONS, ARROW } from '../types'
import type { Action, Answers, Task } from '../types'

const KEY_TO_ACTION: Record<string, Action> = {
  ArrowUp: 'UP', ArrowDown: 'DOWN', ArrowLeft: 'LEFT', ArrowRight: 'RIGHT',
  w: 'UP', s: 'DOWN', a: 'LEFT', d: 'RIGHT',
}
const PAD_AREA: Record<Action, string> = { UP: '1 / 2', LEFT: '2 / 1', DOWN: '2 / 2', RIGHT: '2 / 3' }

export default function Tasks() {
  const [tasks, setTasks] = useState<Task[] | null>(null)
  const [answers, setAnswers] = useState<Answers>({})
  const [i, setI] = useState(0)
  const [error, setError] = useState<string | null>(null)
  // The answer handler reads the current task from a ref and ignores input while a save
  // is in flight, so a fast second keypress can't be recorded against the previous task.
  const iRef = useRef(0)
  const saving = useRef(false)
  const go = useCallback((n: number) => { iRef.current = n; setI(n) }, [])

  useEffect(() => {
    Promise.all([api.tasks(), api.answers()])
      .then(([t, a]) => {
        setTasks(t)
        setAnswers(a)
        const first = t.findIndex(x => !a[x.task_id])
        go(first === -1 ? 0 : first)
      })
      .catch(e => setError(e.message))
  }, [go])

  const task = tasks?.[i]

  const answer = useCallback(async (move: Action) => {
    const current = tasks?.[iRef.current]
    if (!tasks || !current || saving.current || !current.valid_actions.includes(move)) return
    saving.current = true
    try {
      setAnswers(await api.answer(current.task_id, move))
      go(Math.min(iRef.current + 1, tasks.length - 1))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      saving.current = false
    }
  }, [tasks, go])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const move = KEY_TO_ACTION[e.key]
      if (move) { e.preventDefault(); answer(move) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [answer])

  if (error) return <div className="notice error">{error}. Is the API running? <code>python -m ui.app</code></div>
  if (!tasks || !task) return <div className="notice">{tasks ? 'No tasks found. Run python -m tasks.generate' : 'Loading…'}</div>

  const answered = tasks.filter(t => answers[t.task_id]).length
  const chosen = answers[task.task_id]?.move

  return (
    <div className="tasks">
      <div className="tasks-head">
        <div>
          <span className="eyebrow">Task</span>
          <h1>{task.task_id}</h1>
        </div>
        <div className="progress-wrap">
          <span className="muted">{answered} / {tasks.length} answered</span>
          <div className="progress"><div style={{ width: `${(answered / tasks.length) * 100}%` }} /></div>
        </div>
      </div>

      <div className="tasks-body">
        <Board board={task.board} />
        <div className="side">
          <p className="muted">Which move is best? Use the arrow keys, WASD, or the pad.</p>
          <div className="pad">
            {ACTIONS.map(a => (
              <button
                key={a}
                style={{ gridArea: PAD_AREA[a] }}
                className={`pad-btn${chosen === a ? ' chosen' : ''}`}
                disabled={!task.valid_actions.includes(a)}
                onClick={() => answer(a)}
                title={a}
              >
                {ARROW[a]}
              </button>
            ))}
          </div>
          <div className="nav-row">
            <button className="btn" disabled={i === 0} onClick={() => go(i - 1)}>← Prev</button>
            <button className="btn" disabled={i === tasks.length - 1} onClick={() => go(i + 1)}>Next →</button>
          </div>
        </div>
      </div>

      <div className="dots">
        {tasks.map((t, n) => (
          <button
            key={t.task_id}
            title={t.task_id}
            className={`dot${answers[t.task_id] ? ' done' : ''}${n === i ? ' current' : ''}`}
            onClick={() => go(n)}
          />
        ))}
      </div>
    </div>
  )
}
