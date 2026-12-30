"""Data minimization at the boundary between a local ledger and a model."""

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError


class WorkflowMCP(FastMCP):
    async def call_tool(self, name, arguments):
        try:
            return await super().call_tool(name, arguments)
        except ToolError as exc:
            # SDK exception strings can include entire input records, filenames or request URLs.
            cause = exc.__cause__
            if isinstance(cause, ValidationError):
                message = "Invalid tool arguments or ledger record. Check the input schema."
            elif isinstance(cause, OSError):
                message = "Cannot read or write local data. Check configured directories, files and permissions."
            elif type(cause) is ValueError:
                # Workflow validation messages describe the violated rule without echoing inputs.
                message = str(cause)
            else:
                message = "Tool failed. Check service configuration and any receipt before retrying."
            raise ToolError(message) from None


def client_score(report):
    """Keep actor links usable inside this revision without forwarding account IDs."""
    players = report["players"]
    slots = {player: f"P{index:03d}" for index, player in enumerate(sorted(players), 1)}
    return {
        **report,
        "identity_scope": "revision",
        "players": {slots[player]: counts for player, counts in players.items()},
        "bindings": {actor: slots[player] for actor, player in report["bindings"].items() if actor in report["actors"]},
        "sources": [{**row, "excluded": bool(row["excluded"])} for row in report["sources"]],
    }
