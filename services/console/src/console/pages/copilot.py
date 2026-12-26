from factorypulse.copilot import Copilot


def render(storage, message: str, machine_id=None):
    return Copilot.from_env(storage).answer(message, machine_id)
