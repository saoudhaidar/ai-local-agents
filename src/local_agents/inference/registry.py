from .config import ModelConfig
from .errors import ModelNotFound

class ModelRegistry:
    def __init__(self, models: dict[str, ModelConfig]):
        self._models = dict(models)

    def resolve(self, alias: str) -> ModelConfig:
        try:
            return self._models[alias]
        except KeyError as exc:
            raise ModelNotFound(f"Unknown model alias: {alias}") from exc

    def aliases(self) -> list[str]:
        return sorted(self._models)
