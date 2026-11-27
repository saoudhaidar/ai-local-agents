class InferenceError(RuntimeError):
    pass

class ProviderUnavailable(InferenceError):
    pass

class ModelNotFound(InferenceError):
    pass

class CapabilityNotSupported(InferenceError):
    pass

class InvalidStructuredOutput(InferenceError):
    pass

class RequestTimedOut(InferenceError):
    pass
