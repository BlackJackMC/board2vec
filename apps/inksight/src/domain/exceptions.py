class InkSightDomainError(ValueError):
    """Base error for invalid InkSight domain data."""

class InvalidIdentifierError(InkSightDomainError):
    """An image or region identifier is invalid."""

class InvalidVectorizationJobError(InkSightDomainError):
    """A vectorization job violates domain rules."""

class DuplicateRegionError(InkSightDomainError):
    """Multiple regions use the same region identifier."""

class InvalidVectorizationResultError(InkSightDomainError):
    """A vectorization result is invalid."""