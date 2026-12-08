import asyncio
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,  # Uses your active .venv Python
        args=["notes_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_res = await session.list_tools()
            print("[Part A] Discovered tools:", [t.name for t in tools_res.tools])

            r1 = await session.call_tool("add_note", {"title": "Sprint 4", "content": "Build MCP client"})
            print("[Part A] add_note ->", r1.content[0].text)

            r2 = await session.call_tool("list_notes", {})
            print("[Part A] list_notes ->", r2.content[0].text)

            r3 = await session.call_tool("get_note", {"title": "Sprint 4"})
            print("[Part A] get_note ->", r3.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())