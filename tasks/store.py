"""Generated tasks plus saved human answers (answers.json next to the tasks file)."""

import datetime
import json
import os


class TaskStore:
    """Tasks plus saved answers. The browser only gets the board and valid
    moves: no expected moves, concepts, or evidence."""

    def __init__(self, tasks_path):
        tasks = [json.loads(line) for line in open(tasks_path)]
        self.public = [{"task_id": t["task_id"], "board": t["board"],
                        "valid_actions": t["valid_actions"]} for t in tasks]
        self.valid = {t["task_id"]: set(t["valid_actions"]) for t in tasks}
        self.answers_path = os.path.join(os.path.dirname(tasks_path), "answers.json")

    def load_answers(self):
        if os.path.exists(self.answers_path):
            return json.load(open(self.answers_path))
        return {}

    def save_answer(self, task_id, move):
        """Returns all answers, or None if the task or move is invalid."""
        if task_id not in self.valid or move not in self.valid[task_id]:
            return None
        answers = self.load_answers()
        answers[task_id] = {"move": move,
                            "answered_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        with open(self.answers_path, "w") as f:
            json.dump(answers, f, indent=2)
        return answers
