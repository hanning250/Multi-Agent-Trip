from __future__ import with_statement

from logging.config import fileConfig
from pathlib import Path

# 在 Alembic 运行时先加载 .env 文件，确保 MYSQL_* 等环境变量可用
try:
    from dotenv import load_dotenv
    _project_root = Path(__file__).resolve().parents[1]
    _env_path = _project_root / ".env"
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path, override=True)
except ImportError:
    pass

from alembic import context
from sqlalchemy import create_engine, pool

from db.base import Base, _build_database_url
import db.models  # noqa: F401  确保 ORM 模型注册到 Base.metadata

config = context.config

fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline():
    url = _build_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    # Use URL object directly — str(URL) + engine_from_config can mangle passwords.
    connectable = create_engine(
        _build_database_url(),
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
