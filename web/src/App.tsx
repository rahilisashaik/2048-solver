import { NavLink, Route, Routes } from 'react-router-dom'
import Home from './pages/Home'
import Solver from './pages/Solver'
import Tasks from './pages/Tasks'

export default function App() {
  return (
    <>
      <header className="nav">
        <NavLink to="/" className="brand">
          <span className="logo"><i /><i /><i /><i /></span>
          2048 Lab
        </NavLink>
        <nav>
          <NavLink to="/tasks">Tasks</NavLink>
          <NavLink to="/solver">Solver</NavLink>
        </nav>
      </header>
      <main className="page">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/tasks" element={<Tasks />} />
          <Route path="/solver" element={<Solver />} />
          <Route path="*" element={<Home />} />
        </Routes>
      </main>
    </>
  )
}
