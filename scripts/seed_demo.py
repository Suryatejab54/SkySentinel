"""Create a SQLite database holding the synthetic demo scenario.

    python scripts/seed_demo.py [path]      (default: data/demo.db)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import tools  # noqa: E402
from src.config import Config  # noqa: E402
from src.db import connect  # noqa: E402
from src.scenario import DEMO_ID, load_demo  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "data/demo.db"
conn = connect(path)
load_demo(conn, Config())
print(f"Seeded {path}")
print(tools.summarize_patrol(conn, DEMO_ID)["sentence"])
for alert in tools.get_alerts(conn, DEMO_ID):
    print(f"  {alert['alert_id']} [{alert['severity']}] {alert['headline']}")
