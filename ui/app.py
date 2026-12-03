"""Backend for the web app: JSON API under /api, plus the built React app
from web/dist if it exists.

Usage (from the project root):
    python -m ui.app                 # API on :8000 (and the built app, if any)
    cd web && npm run dev            # dev server with hot reload, proxies /api here
"""

import argparse
import glob
import json
import mimetypes
import os
import random
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tasks.store import TaskStore
from ui.solver import SessionHolder, list_checkpoints

DIST = os.path.abspath("web/dist")


def newest_tasks_file():
    files = glob.glob("tasks/generated/*/tasks.jsonl")
    return max(files, key=os.path.getmtime) if files else None


def make_handler(store, solver):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype="application/json", status=200):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, status=200):
            self._send(json.dumps(obj), status=status)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n)) if n else {}

        def _static(self):
            index = os.path.join(DIST, "index.html")
            if not os.path.exists(index):
                return self._send("Web app not built. Run: cd web && npm run build "
                                  "(or npm run dev for development)", "text/plain", 404)
            path = os.path.abspath(os.path.join(DIST, self.path.split("?")[0].lstrip("/")))
            if not path.startswith(DIST + os.sep) or not os.path.isfile(path):
                path = index  # single-page app: unknown routes get index.html
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            self._send(open(path, "rb").read(), ctype)

        def do_GET(self):
            if self.path == "/api/tasks" and store:
                self._json(store.public)
            elif self.path == "/api/answers" and store:
                self._json(store.load_answers())
            elif self.path == "/api/solver/checkpoints":
                self._json(list_checkpoints())
            elif self.path.startswith("/api/"):
                self._json({"error": "not found"}, 404)
            else:
                self._static()

        def do_POST(self):
            try:
                body = self._body()
                if self.path == "/api/answers" and store:
                    answers = store.save_answer(body.get("task_id"), body.get("move"))
                    if answers is None:
                        return self._json({"error": "invalid task or move"}, 400)
                    self._json(answers)
                elif self.path == "/api/solver/new":
                    seed = body.get("seed")
                    seed = random.randrange(2**31) if seed is None else int(seed)
                    self._json(solver.new(body.get("agent"), seed, body.get("checkpoint")))
                elif self.path == "/api/solver/step":
                    self._json(solver.step())
                else:
                    self._json({"error": "not found"}, 404)
            except (ValueError, KeyError, TypeError) as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # anything else: report it instead of dropping the connection (a 502 via the dev proxy)
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def log_message(self, *args):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=None, help="default: newest tasks/generated/*/tasks.jsonl")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    tasks_path = args.tasks or newest_tasks_file()
    store = TaskStore(tasks_path) if tasks_path else None
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, SessionHolder()))
    print(f"http://127.0.0.1:{args.port}  (tasks: {tasks_path or 'none'})")
    server.serve_forever()


if __name__ == "__main__":
    main()
