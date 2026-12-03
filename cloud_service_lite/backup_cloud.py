"""Copy the cloud database to a dated backup file (safe while the cloud is running).

    python backup_cloud.py            -> cloud_data/backups/cloud-YYYYmmdd-HHMMSS.db
"""
import sqlite3
from datetime import datetime

import main

out = main.DB_PATH.parent / "backups"
out.mkdir(parents=True, exist_ok=True)
target = out / f"cloud-{datetime.now():%Y%m%d-%H%M%S}.db"
src = sqlite3.connect(str(main.DB_PATH))
dst = sqlite3.connect(str(target))
src.backup(dst)
dst.close()
src.close()
print("backup written:", target)
