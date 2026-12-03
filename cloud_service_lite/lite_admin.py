"""Create sites and computers directly in the lite cloud's database.

    python lite_admin.py site  siteA "Main office" Asia/Colombo
    python lite_admin.py device siteA "Laptop 1"        (prints the device key once)
    python lite_admin.py list
    python lite_admin.py revoke <device_id>

Works with or without the cloud running. Never share the printed keys.
"""
import sys

import main


def usage():
    print(__doc__)
    raise SystemExit(1)


def run():
    if len(sys.argv) < 2:
        usage()
    cmd = sys.argv[1]
    main.init_db()
    with main.db(write=True) as conn:
        if cmd == "site" and len(sys.argv) >= 4:
            tz = sys.argv[4] if len(sys.argv) > 4 else "UTC"
            main.ZoneInfo(tz)
            main.make_site(conn, sys.argv[2], sys.argv[3], tz)
            print("site ready:", sys.argv[2])
        elif cmd == "device" and len(sys.argv) >= 4:
            if not conn.execute("SELECT 1 FROM sites WHERE id=?", (sys.argv[2],)).fetchone():
                raise SystemExit("unknown site: " + sys.argv[2])
            did, key = main.make_device(conn, sys.argv[2], sys.argv[3])
            print(f"DEVICE_ID={did}\nDEVICE_KEY={key}\nSITE_ID={sys.argv[2]}\n(keep the key secret; it cannot be shown again)")
        elif cmd == "list":
            for r in conn.execute("SELECT id, site_id, name, revoked, last_seen_at FROM devices ORDER BY site_id, name"):
                print(dict(r))
            print("cloud_id:", conn.execute("SELECT value FROM cloud_info WHERE key='cloud_id'").fetchone()[0])
        elif cmd == "revoke" and len(sys.argv) >= 3:
            conn.execute("UPDATE devices SET revoked=1 WHERE id=?", (sys.argv[2],))
            print("revoked", sys.argv[2])
        else:
            usage()


run()
