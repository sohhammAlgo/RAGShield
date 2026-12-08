"""Application errors mapped to a consistent JSON envelope."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFound(AppError):
    status_code, code = 404, "not_found"


class Conflict(AppError):
    status_code, code = 409, "conflict"


class InvalidInput(AppError):
    status_code, code = 422, "invalid_input"


class PayloadTooLarge(AppError):
    status_code, code = 413, "payload_too_large"


class UnsupportedFile(AppError):
    status_code, code = 415, "unsupported_file"


class LLMUnavailable(AppError):
    status_code, code = 503, "llm_unavailable"


class ModelNotFound(AppError):
    status_code, code = 503, "llm_model_missing"


class LLMTimeout(AppError):
    status_code, code = 504, "llm_timeout"


class EmbeddingUnavailable(AppError):
    status_code, code = 503, "embedding_unavailable"


class EmbeddingMismatch(AppError):
    status_code, code = 409, "embedding_model_mismatch"
