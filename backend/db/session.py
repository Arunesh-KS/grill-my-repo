from collections.abc import Generator

from sqlmodel import Session, SQLModel, create_engine

from backend.config import settings

engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,  # Tests connection health before using pooled connections
)


def init_db() -> None:
    # Import models here so SQLModel registers all table classes before create_all()
    import backend.db.models  # noqa: F401

    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session