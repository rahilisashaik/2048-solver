"""Local UI for doing generated tasks by hand.

Usage (from the project root):
    python -m tasks.ui --tasks tasks/generated/v2/tasks.jsonl
then open http://127.0.0.1:8000

Answers are saved to answers.json next to the tasks file.
"""

import argparse
import datetime
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>2048 tasks</title>
<style>
  body { font-family: system-ui, sans-serif; background: #f4f4f5; color: #18181b;
         display: flex; flex-direction: column; align-items: center; margin-top: 40px; }
  #board { display: grid; grid-template-columns: repeat(4, 90px); gap: 8px;
           background: #a1a1aa; padding: 8px; border-radius: 8px; }
  .cell { width: 90px; height: 90px; border-radius: 6px; display: flex; align-items: center;
          justify-content: center; font-weight: 700; font-size: 26px; background: #e4e4e7; }
  .moves { margin-top: 20px; display: grid; grid-template-columns: repeat(3, 90px); gap: 8px; }
  button { padding: 12px; font-size: 15px; border: 1px solid #71717a; border-radius: 6px;
           background: white; cursor: pointer; }
  button:disabled { opacity: 0.3; cursor: default; }
  button.chosen { background: #2563eb; color: white; border-color: #2563eb; }
  .nav { margin-top: 20px; display: flex; gap: 12px; align-items: center; }
  .hint { color: #71717a; font-size: 13px; margin-top: 12px; }
</style></head>
<body>
  <h2 id="title"></h2>
  <div id="board"></div>
  <div class="moves">
    <span></span><button data-m="UP">UP</button><span></span>
    <button data-m="LEFT">LEFT</button><button data-m="DOWN">DOWN</button><button data-m="RIGHT">RIGHT</button>
  </div>
  <div class="nav">
    <button id="prev">&larr; prev</button>
    <span id="progress"></span>
    <button id="next">next &rarr;</button>
  </div>
  <div class="hint">Arrow keys or WASD to answer. Answering moves to the next task.</div>
<script>
let tasks = [], answers = {}, i = 0;
const KEYS = {ArrowUp:"UP", ArrowDown:"DOWN", ArrowLeft:"LEFT", ArrowRight:"RIGHT",
              w:"UP", s:"DOWN", a:"LEFT", d:"RIGHT"};

function color(v) {
  if (!v) return ["#e4e4e7", "#18181b"];
  const e = Math.log2(v), t = Math.min(e / 11, 1);
  const hue = 200 - 180 * t, light = 85 - 45 * t;
  return [`hsl(${hue} 70% ${light}%)`, light < 60 ? "white" : "#18181b"];
}

function render() {
  const t = tasks[i];
  document.getElementById("title").textContent = t.task_id;
  const board = document.getElementById("board");
  board.innerHTML = "";
  for (const v of t.board.flat()) {
    const c = document.createElement("div");
    c.className = "cell";
    [c.style.background, c.style.color] = color(v);
    c.textContent = v || "";
    board.appendChild(c);
  }
  const chosen = answers[t.task_id]?.move;
  for (const b of document.querySelectorAll("button[data-m]")) {
    b.disabled = !t.valid_actions.includes(b.dataset.m);
    b.classList.toggle("chosen", b.dataset.m === chosen);
  }
  const done = tasks.filter(x => answers[x.task_id]).length;
  document.getElementById("progress").textContent =
    `${i + 1} / ${tasks.length}  (${done} answered)`;
}

async function answer(move) {
  const t = tasks[i];
  if (!t.valid_actions.includes(move)) return;
  const r = await fetch("/api/answers", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({task_id: t.task_id, move})});
  answers = await r.json();
  if (i < tasks.length - 1) i++;
  render();
}

document.querySelectorAll("button[data-m]").forEach(b => b.onclick = () => answer(b.dataset.m));
document.getElementById("prev").onclick = () => { if (i > 0) { i--; render(); } };
document.getElementById("next").onclick = () => { if (i < tasks.length - 1) { i++; render(); } };
document.addEventListener("keydown", e => { if (KEYS[e.key]) { e.preventDefault(); answer(KEYS[e.key]); } });

(async () => {
  tasks = await (await fetch("/api/tasks")).json();
  answers = await (await fetch("/api/answers")).json();
  const firstOpen = tasks.findIndex(t => !answers[t.task_id]);
  i = firstOpen === -1 ? 0 : firstOpen;
  render();
})();
</script></body></html>
"""


def make_handler(tasks_path, answers_path):
    # Only what's needed to answer: no expected moves, concepts, or evidence.
    tasks = [json.loads(line) for line in open(tasks_path)]
    public = [{"task_id": t["task_id"], "board": t["board"], "valid_actions": t["valid_actions"]}
              for t in tasks]
    valid = {t["task_id"]: set(t["valid_actions"]) for t in tasks}

    def load_answers():
        if os.path.exists(answers_path):
            return json.load(open(answers_path))
        return {}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype="application/json", status=200):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/tasks":
                self._send(json.dumps(public))
            elif self.path == "/api/answers":
                self._send(json.dumps(load_answers()))
            else:
                self._send('{"error": "not found"}', status=404)

        def do_POST(self):
            if self.path != "/api/answers":
                return self._send('{"error": "not found"}', status=404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tid, move = body.get("task_id"), body.get("move")
            if tid not in valid or move not in valid[tid]:
                return self._send('{"error": "invalid task or move"}', status=400)
            answers = load_answers()
            answers[tid] = {"move": move,
                            "answered_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            with open(answers_path, "w") as f:
                json.dump(answers, f, indent=2)
            self._send(json.dumps(answers))

        def log_message(self, *args):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="tasks/generated/v2/tasks.jsonl")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    answers_path = os.path.join(os.path.dirname(args.tasks), "answers.json")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.tasks, answers_path))
    print(f"serving {args.tasks} at http://127.0.0.1:{args.port}  (answers -> {answers_path})")
    server.serve_forever()


if __name__ == "__main__":
    main()
