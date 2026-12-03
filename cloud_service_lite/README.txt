FacialIQ cloud - LITE (no Docker)
Run:      double-click START_CLOUD.bat   (or in a terminal: python -m uvicorn main:app --host 0.0.0.0 --port 8080)
Setup:    copy cloud.env.example cloud.env, set ADMIN_TOKEN
Admin:    python lite_admin.py site siteA "Main" Asia/Colombo
          python lite_admin.py device siteA "Laptop 1"     -> prints DEVICE_KEY for facialiq.env
Backup:   python backup_cloud.py
Data:     cloud_data\cloud.db  (one file; never put it on GitHub)
