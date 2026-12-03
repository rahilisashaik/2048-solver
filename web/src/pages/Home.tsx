import { Link } from 'react-router-dom'

export default function Home() {
  return (
    <div className="home">
      <h1>2048 <span className="grad">Lab</span></h1>
      <p className="sub">Label board tasks by hand, or watch an agent play a full game move by move.</p>
      <div className="cards">
        <Link to="/tasks" className="card">
          <h2>Tasks</h2>
          <p>Answer generated board positions. Your answers are saved locally.</p>
          <span className="card-go">Open →</span>
        </Link>
        <Link to="/solver" className="card">
          <h2>Solver</h2>
          <p>Run the DQN or a random agent and watch every decision it makes.</p>
          <span className="card-go">Open →</span>
        </Link>
      </div>
    </div>
  )
}
