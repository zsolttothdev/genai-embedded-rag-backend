from sqlalchemy import select, func

async def seed_data(db):
    """Seed demo data if the database is empty."""
    import os
    