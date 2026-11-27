from .config import AppConfig
from .providers.mlx import MLXProvider
from .providers.ollama import OllamaProvider

def build_providers(config: AppConfig):
    result = {}
    for name, item in config.providers.items():
        if not item.enabled:
            continue
        if name == "ollama":
            result[name] = OllamaProvider(item)
        elif name == "mlx":
            result[name] = MLXProvider(item)
    return result
