from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"        # example/start datasets live here
OUTPUT_DIR = BASE_DIR / "output"    # default save folder
LOG_FILE = BASE_DIR / "logs" / "dash_debug.log"

for folder in (OUTPUT_DIR, LOG_FILE.parent):
    folder.mkdir(parents=True, exist_ok=True)