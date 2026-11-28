"""Project-specific exception hierarchy.

Every failure mode raises an explicit, typed exception instead of returning
None or letting a bare library error propagate without context.
"""

from __future__ import annotations


class NasCreditError(Exception):
    """Base class for all errors raised by this package."""


class DatasetMismatchError(NasCreditError):
    """The OpenML id resolved to a dataset with an unexpected name."""


class NotFittedError(NasCreditError):
    """A transformer was used before calling ``fit``."""


class SpecValidationError(NasCreditError):
    """An architecture specification contains invalid values."""


class SearchError(NasCreditError):
    """An architecture search produced no usable result."""


class ContainerRunError(NasCreditError):
    """The Auto-PyTorch Docker container exited with an error."""
