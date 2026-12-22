from contextlib import asynccontextmanager

from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession

from app.config import settings

NEO4J_URI = settings.neo4j_uri
NEO4J_USER = settings.neo4j_user
NEO4J_PASSWORD = settings.neo4j_password
NEO4J_DATABASE = settings.neo4j_database
NEO4J_INDEX = settings.neo4j_index

_driver: AsyncDriver | None = None


async def connect_neo4j() -> None:
    """Create the driver and verify connectivity. Must be called on app startup."""
    global _driver
    _driver = AsyncGraphDatabase.driver(
        NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
    )
    await _driver.verify_connectivity()


async def close_neo4j() -> None:
    """Close the driver. Must be called on app shutdown."""
    global _driver
    if _driver is not None:
        await _driver.close()
        _driver = None


def get_neo4j_driver() -> AsyncDriver:
    if _driver is None:
        raise RuntimeError(
            "Neo4j driver is not initialized. "
            "Ensure connect_neo4j() was executed during app startup."
        )
    return _driver


@asynccontextmanager
async def get_neo4j_session() -> AsyncSession:
    """FastAPI dependency: provides a Neo4j async session for the configured database."""
    driver = get_neo4j_driver()
    async with driver.session(database=NEO4J_DATABASE) as session:
        yield session
