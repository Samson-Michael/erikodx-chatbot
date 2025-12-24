# Lightweight, CPU-friendly Q-table agent for chatbot dialogue policy
import numpy as np
import os
import json
import random

class RLAgent:
    def __init__(self,
                 n_states=16,
                 n_actions=5,
                 lr=0.2,
                 gamma=0.9,
                 epsilon=0.2,
                 qtable_path="C:/Users/USER/Desktop/chatbot_project/rl_qtable.npy",
                 meta_path="C:/Users/USER/Desktop/chatbot_project/rl_meta.json"):
        """
        n_states: discrete states (small)
        n_actions: discrete actions
        Actions defined in chatbot_v5.3:
          0 = follow_rule (default)
          1 = ask_clarifying_question
          2 = offer_registration_or_cta
          3 = elaborate (give more details)
          4 = handoff_to_human / escalation
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon

        self.qtable_path = qtable_path
        self.meta_path = meta_path

        # Initialize or load Q-table
        if os.path.exists(self.qtable_path):
            try:
                self.q_table = np.load(self.qtable_path)
                if self.q_table.shape != (n_states, n_actions):
                    self.q_table = np.zeros((n_states, n_actions))
            except Exception:
                self.q_table = np.zeros((n_states, n_actions))
        else:
            self.q_table = np.zeros((n_states, n_actions))

        # meta (like visits) for simple diagnostics
        self.meta = {"visits": 0}
        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r") as f:
                    m = json.load(f)
                    self.meta.update(m)
            except Exception:
                pass

    def state_index(self, key_idx: int) -> int:
        """Ensure state index within table bounds"""
        return int(key_idx % self.n_states)

    def choose_action(self, state_idx: int):
        s = self.state_index(state_idx)
        if random.random() < self.epsilon:
            a = random.randint(0, self.n_actions - 1)
        else:
            a = int(np.argmax(self.q_table[s]))
        return a

    def update(self, state_idx: int, action: int, reward: float, next_state_idx: int):
        s = self.state_index(state_idx)
        ns = self.state_index(next_state_idx)
        best_next = float(np.max(self.q_table[ns]))
        td = reward + self.gamma * best_next - self.q_table[s, action]
        self.q_table[s, action] += self.lr * td
        self.meta["visits"] = self.meta.get("visits", 0) + 1

    def save(self):
        try:
            np.save(self.qtable_path, self.q_table)
            with open(self.meta_path, "w") as f:
                json.dump(self.meta, f)
        except Exception as e:
            print("RL save error:", e)
