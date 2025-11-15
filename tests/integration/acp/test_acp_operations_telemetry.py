"""
Integration tests for ACP operations telemetry.

Tests that ACP operations (execute, read_text_file, write_text_file) properly
emit tool_call notifications to the ACP client, enabling progress tracking in the UI.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from acp import InitializeRequest, NewSessionRequest, PromptRequest
from acp.helpers import text_block
from acp.schema import ClientCapabilities, Implementation, StopReason
from acp.stdio import spawn_agent_process

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))

from test_client import TestClient  # noqa: E402

CONFIG_PATH = TEST_DIR / "fastagent.config.yaml"
END_TURN: StopReason = "end_turn"


def get_fast_agent_cmd_with_terminal() -> tuple:
    """Build fast-agent command with terminal support."""
    return (
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(CONFIG_PATH),
        "--transport",
        "acp",
        "--model",
        "passthrough",
        "--name",
        "fast-agent-acp-telemetry-test",
        "--shell",
    )


def get_fast_agent_cmd_with_filesystem() -> tuple:
    """Build fast-agent command with filesystem support."""
    return (
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(CONFIG_PATH),
        "--transport",
        "acp",
        "--model",
        "passthrough",
        "--name",
        "fast-agent-acp-telemetry-test",
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_execute_tool_emits_telemetry() -> None:
    """Test that the execute tool (ACP terminal) emits tool_call notifications."""
    client = TestClient()

    async with spawn_agent_process(
        lambda _: client, *get_fast_agent_cmd_with_terminal()
    ) as (connection, _process):
        # Initialize with terminal support
        init_request = InitializeRequest(
            protocolVersion=1,
            clientCapabilities=ClientCapabilities(
                fs={"readTextFile": True, "writeTextFile": True},
                terminal=True,
            ),
            clientInfo=Implementation(name="pytest-telemetry-client", version="0.0.1"),
        )
        await connection.initialize(init_request)

        # Create session
        session_response = await connection.newSession(
            NewSessionRequest(mcpServers=[], cwd=str(TEST_DIR))
        )
        session_id = session_response.sessionId

        # Clear any initial notifications
        client.notifications.clear()

        # Call execute tool using passthrough model directive
        prompt_text = '***CALL_TOOL execute {"command": "echo test"}'
        await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Verify we received tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        assert len(tool_notifications) >= 1, "Expected tool_call notifications for execute"

        # First notification should be tool_call with pending status
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert first_notif.update.status == "pending"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")

        # Should have a completion notification
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.sessionUpdate == "tool_call_update"
            assert last_notif.update.status in ["completed", "failed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_read_text_file_emits_telemetry() -> None:
    """Test that read_text_file (ACP filesystem) emits tool_call notifications."""
    client = TestClient()

    async with spawn_agent_process(
        lambda _: client, *get_fast_agent_cmd_with_filesystem()
    ) as (connection, _process):
        # Initialize with filesystem support
        init_request = InitializeRequest(
            protocolVersion=1,
            clientCapabilities=ClientCapabilities(
                fs={"readTextFile": True, "writeTextFile": True},
                terminal=False,
            ),
            clientInfo=Implementation(name="pytest-telemetry-client", version="0.0.1"),
        )
        await connection.initialize(init_request)

        # Create session
        session_response = await connection.newSession(
            NewSessionRequest(mcpServers=[], cwd=str(TEST_DIR))
        )
        session_id = session_response.sessionId

        # Clear any initial notifications
        client.notifications.clear()

        # Call read_text_file tool using passthrough model directive
        prompt_text = '***CALL_TOOL read_text_file {"path": "/test/file.txt"}'
        await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Verify we received tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        assert (
            len(tool_notifications) >= 1
        ), "Expected tool_call notifications for read_text_file"

        # First notification should be tool_call with pending status
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert first_notif.update.status == "pending"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")

        # Should have a completion notification
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.sessionUpdate == "tool_call_update"
            assert last_notif.update.status in ["completed", "failed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_write_text_file_emits_telemetry() -> None:
    """Test that write_text_file (ACP filesystem) emits tool_call notifications."""
    client = TestClient()

    async with spawn_agent_process(
        lambda _: client, *get_fast_agent_cmd_with_filesystem()
    ) as (connection, _process):
        # Initialize with filesystem support
        init_request = InitializeRequest(
            protocolVersion=1,
            clientCapabilities=ClientCapabilities(
                fs={"readTextFile": True, "writeTextFile": True},
                terminal=False,
            ),
            clientInfo=Implementation(name="pytest-telemetry-client", version="0.0.1"),
        )
        await connection.initialize(init_request)

        # Create session
        session_response = await connection.newSession(
            NewSessionRequest(mcpServers=[], cwd=str(TEST_DIR))
        )
        session_id = session_response.sessionId

        # Clear any initial notifications
        client.notifications.clear()

        # Call write_text_file tool using passthrough model directive
        prompt_text = '***CALL_TOOL write_text_file {"path": "/test/output.txt", "content": "test content"}'
        await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Verify we received tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        assert (
            len(tool_notifications) >= 1
        ), "Expected tool_call notifications for write_text_file"

        # First notification should be tool_call with pending status
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert first_notif.update.status == "pending"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")

        # Should have a completion notification
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.sessionUpdate == "tool_call_update"
            assert last_notif.update.status in ["completed", "failed"]


async def _wait_for_notifications(
    client: TestClient, count: int = 1, timeout: float = 2.0
) -> None:
    """Wait for the ACP client to receive specified number of notifications."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if len(client.notifications) >= count:
            return
        await asyncio.sleep(0.05)
    # Don't raise error, just return - timing can vary
