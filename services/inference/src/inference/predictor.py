from factorypulse.models import EnsembleModel


class Predictor:
    def __init__(self, model: EnsembleModel):
        self.model = model

    def predict(self, machine_id: str, readings):
        return self.model.predict(machine_id, readings)
