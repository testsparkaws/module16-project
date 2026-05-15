from fastapi import HTTPException, status


class AppError(Exception):
    """Base application error."""
    def __init__(self, message: str, code: str = "APP_ERROR"):
        self.message = message
        self.code = code
        super().__init__(message)


class DocumentNotFoundError(AppError):
    def __init__(self, document_id: str):
        super().__init__(f"Document '{document_id}' not found", "DOC_NOT_FOUND")


class DocumentProcessingError(AppError):
    def __init__(self, document_id: str, reason: str):
        super().__init__(
            f"Failed to process document '{document_id}': {reason}",
            "DOC_PROCESSING_ERROR"
        )


class UnsupportedFileTypeError(AppError):
    def __init__(self, file_type: str, allowed: list[str]):
        super().__init__(
            f"File type '{file_type}' not supported. Allowed: {', '.join(allowed)}",
            "UNSUPPORTED_FILE_TYPE"
        )


class FileTooLargeError(AppError):
    def __init__(self, size_mb: float, max_mb: int):
        super().__init__(
            f"File size {size_mb:.1f}MB exceeds maximum {max_mb}MB",
            "FILE_TOO_LARGE"
        )


class EmbeddingError(AppError):
    def __init__(self, reason: str):
        super().__init__(f"Embedding generation failed: {reason}", "EMBEDDING_ERROR")


class StorageError(AppError):
    def __init__(self, reason: str):
        super().__init__(f"Storage operation failed: {reason}", "STORAGE_ERROR")


# ─── HTTP exception mappers ──────────────────────────────

def to_http_exception(error: AppError) -> HTTPException:
    code_to_status = {
        "DOC_NOT_FOUND": status.HTTP_404_NOT_FOUND,
        "UNSUPPORTED_FILE_TYPE": status.HTTP_422_UNPROCESSABLE_ENTITY,
        "FILE_TOO_LARGE": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        "DOC_PROCESSING_ERROR": status.HTTP_500_INTERNAL_SERVER_ERROR,
        "EMBEDDING_ERROR": status.HTTP_502_BAD_GATEWAY,
        "STORAGE_ERROR": status.HTTP_502_BAD_GATEWAY,
    }
    http_status = code_to_status.get(error.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
    return HTTPException(
        status_code=http_status,
        detail={"error": error.code, "message": error.message},
    )
