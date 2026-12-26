from typing import TypedDict


class CopilotState(TypedDict, total=False):
    message: str
    machine_id: str
    intent: str
    result: dict
