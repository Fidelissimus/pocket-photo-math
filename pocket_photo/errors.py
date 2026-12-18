"""Exceptions raised by the project, all sharing one catchable base class."""


class PocketPhotoError(Exception):
    """Base class for every error this project raises deliberately."""


class ImageFormatError(PocketPhotoError):
    """An image file is damaged or uses an unsupported format."""


class ModelFormatError(PocketPhotoError):
    """A photo model file is damaged or internally inconsistent."""


class AnalysisError(PocketPhotoError):
    """The reference photo could not be analysed."""
