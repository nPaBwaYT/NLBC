"""Service layer: state, journal, projects, errors as Result."""

from fuzzy_app.service.journal import Journal, JournalEntry
from fuzzy_app.service.result import Result
from fuzzy_app.service.workspace import (
    COUNT_MAX,
    COUNT_MIN,
    FILTER_FIELDS,
    ClusteringView,
    FuzzyWorkspaceService,
    ObjectFilter,
    ObjectInfo,
    OperationRecord,
)

__all__ = [
    "COUNT_MAX",
    "COUNT_MIN",
    "FILTER_FIELDS",
    "ClusteringView",
    "FuzzyWorkspaceService",
    "Journal",
    "JournalEntry",
    "ObjectFilter",
    "ObjectInfo",
    "OperationRecord",
    "Result",
]
