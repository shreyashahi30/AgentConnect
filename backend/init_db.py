"""Initialise the database schema.

    python -m backend.init_db           # create tables (idempotent)
    python -m backend.init_db --reset   # DROP and recreate all tables (local dev only)
"""
import argparse

from backend.config import get_settings
from backend.database import Base, get_engine, init_db


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    args = parser.parse_args()
    if args.reset:
        from backend import models  # noqa: F401
        Base.metadata.drop_all(get_engine())
        print("Dropped all tables.")
    info = init_db()
    print(f"Database initialised at {get_settings().public_dict()['database_url']}: {info}")


if __name__ == "__main__":
    main()
