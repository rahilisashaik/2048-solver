export type Action = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT'
export const ACTIONS: Action[] = ['UP', 'DOWN', 'LEFT', 'RIGHT']
export const ARROW: Record<Action, string> = { UP: '↑', DOWN: '↓', LEFT: '←', RIGHT: '→' }

export type Grid = number[][]
export type AgentName = 'dqn' | 'random'

export interface Task {
  task_id: string
  board: Grid
  valid_actions: Action[]
}

export type Answers = Record<string, { move: Action; answered_at: string }>

export interface GameState {
  board: Grid
  score: number
  moves: number
  max_tile: number
  done: boolean
  seed: number
}

export interface NewGame extends GameState {
  agent: AgentName
}

export interface StepResult extends GameState {
  before: Grid
  after: Grid
  action: Action
  valid_actions: Action[]
  q_values: number[] | null // order: UP, DOWN, LEFT, RIGHT
  reward: number
  spawn: [number, number] | null
}
