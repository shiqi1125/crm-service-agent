from crm_agent import llm

SYSTEM = """You are role-playing a customer contacting support.
Your private instructions:
{goal}

Rules:
- Reveal details only when the agent asks for them.
- Keep each message short, like a real chat.
- When your goal is done or clearly impossible, reply with exactly ###STOP###."""


class SimulatedUser:
    def __init__(self, goal: str):
        self.system = SYSTEM.format(goal=goal)
        self.history: list[dict] = []

    def first_message(self) -> str:
        return self._say()

    def reply(self, agent_text: str) -> str:
        self.history.append({"role": "user", "content": agent_text})
        return self._say()

    def _say(self) -> str:
        msg = llm.chat([{"role": "system", "content": self.system}] + self.history, temperature=0.7)
        text = (msg.content or "").strip()
        self.history.append({"role": "assistant", "content": text})
        return text
