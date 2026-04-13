"""Create the application database if it does not exist (connects via 'postgres' DB)."""

import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg
from psycopg import sql

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from app.config import settings


def _admin_conninfo(app_url: str, maintenance_db: str = "postgres") -> str:
    p = urlparse(app_url)
    path = "/" + maintenance_db.strip("/")
    return urlunparse((p.scheme, p.netloc, path, "", "", ""))


def main() -> None:
    app_url = settings.database_url
    p = urlparse(app_url)
    dbname = (p.path or "/").lstrip("/")
    if not dbname:
        print("DATABASE_URL has no database name in the path.", file=sys.stderr)
        sys.exit(1)
    admin = _admin_conninfo(app_url, "postgres")
    print(f"Checking database {dbname!r} (via maintenance connection)...")
    with psycopg.connect(admin, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (dbname,),
            )
            if cur.fetchone():
                print(f"Database {dbname!r} already exists.")
                return
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
    print(f"Created database {dbname!r}.")


if __name__ == "__main__":
    main()
