class ClassificationInputError(ValueError):
    """The request does not contain the data needed for classification."""


class ClassificationModelError(RuntimeError):
    """The classifier failed or returned an invalid prediction batch."""


class ImageRetrievalError(RuntimeError):
    """Image retrieval failed before classification."""


class ImageNotFoundError(ImageRetrievalError):
    """The referenced CDN image does not exist."""


class ImageDownloadUnavailableError(ImageRetrievalError):
    """The CDN cannot currently serve the image."""


class ImageDownloadTimeoutError(ImageDownloadUnavailableError):
    """Image download exceeded its time budget."""


class ImageDownloadTooLargeError(ImageRetrievalError):
    """The referenced image exceeds the download limit."""


class DownloadedImageInvalidError(ImageRetrievalError):
    """The referenced object is not a usable image."""
