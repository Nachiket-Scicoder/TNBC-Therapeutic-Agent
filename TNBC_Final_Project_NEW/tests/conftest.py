import re
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path(request):
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    path = Path("outputs") / "pytest_tmp" / safe_name
    path.mkdir(parents=True, exist_ok=True)
    return path
