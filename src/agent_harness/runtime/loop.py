"""Small async loop helpers."""
import asyncio


async def run_once(awaitable):
    return await asyncio.create_task(awaitable)
