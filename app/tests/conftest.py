import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from fuzzy_app.service import FuzzyWorkspaceService  # noqa: E402


@pytest.fixture
def svc(tmp_path):
    s = FuzzyWorkspaceService(log_path=tmp_path / "logs" / "app.log")
    yield s
    s.journal.close()
