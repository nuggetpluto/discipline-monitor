"""Точка входа Streamlit Community Cloud. Локальные архивы не подключаются."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), init_globals={"PUBLIC_APP": True})
