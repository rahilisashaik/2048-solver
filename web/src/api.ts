import type { Action, AgentName, Answers, NewGame, StepResult, Task } from './types'

async function request<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, body === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const text = await res.text()
  let data: unknown
  try { data = JSON.parse(text) } catch { throw new Error(`${res.status} ${res.statusText}`) }
  if (!res.ok) throw new Error((data as { error?: string }).error ?? res.statusText)
  return data as T
}

export const api = {
  tasks: () => request<Task[]>('/api/tasks'),
  answers: () => request<Answers>('/api/answers'),
  answer: (task_id: string, move: Action) => request<Answers>('/api/answers', { task_id, move }),
  checkpoints: () => request<string[]>('/api/solver/checkpoints'),
  newGame: (agent: AgentName, checkpoint: string | null, seed: number | null) =>
    request<NewGame>('/api/solver/new', { agent, checkpoint, seed }),
  step: () => request<StepResult>('/api/solver/step', {}),
}
