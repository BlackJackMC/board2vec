class ClassificationInputError(ValueError):
    """The request does not contain the data needed for classification."""


class ClassificationModelError(RuntimeError):
    """The classifier failed or returned an invalid prediction batch."""
