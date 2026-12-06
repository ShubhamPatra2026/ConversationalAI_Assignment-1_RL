import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def datadir(tmp_path):
    shutil.copy(ROOT / "data" / "rules.json", tmp_path / "rules.json")
    return tmp_path


@pytest.fixture
def settings(datadir):
    from servicemate.config import get_settings
    s = get_settings(provider="mock")
    s.db_path = str(datadir / "library.db")
    s.state_dir = str(datadir / "state")
    s.log_path = str(datadir / "test_log.jsonl")
    Path(s.state_dir).mkdir(exist_ok=True)
    return s


@pytest.fixture
def make_sm(settings):
    from servicemate.agent import ServiceMate

    def _make(member="M1001", date="2026-12-14", fresh=False, **over):
        for k, v in over.items():
            setattr(settings, k, v)
        return ServiceMate(member, date, settings, run_tag="pytest", fresh_session=fresh)
    return _make
