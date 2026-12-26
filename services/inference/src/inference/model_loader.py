from factorypulse.models import EnsembleModel


def load_model(path: str):
    return EnsembleModel.load(path)


class ModelLoader:
    def __init__(self, path: str):
        self.path = path
        self._model = None

    def load(self):
        if self._model is None:
            self._model = load_model(self.path)
        return self._model
