"""
Integration tests for ACP runtime operations telemetry.

Tests that ACP runtime operations (execute, read_text_file, write_text_file)
trigger the same tool call notifications as regular MCP tools.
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


def get_fast_agent_cmd() -> tuple:
    """Build the fast-agent command with appropriate flags."""
    cmd = [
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
        "fast-agent-acp-runtime-telemetry-test",
    ]
    return tuple(cmd)


async def _wait_for_notifications(client: TestClient, count: int = 1, timeout: float = 2.0) -> None:
    """Wait for the ACP client to receive specified number of notifications."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if len(client.notifications) >= count:
            return
        await asyncio.sleep(0.05)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_acp_filesystem_read_triggers_telemetry() -> None:
    """Test that read_text_file operation triggers tool call notifications."""
    client = TestClient()

    # Set up a test file in the client
    test_path = "/test/telemetry_read.txt"
    test_content = "Content for telemetry test"
    client.files[test_path] = test_content

    async with spawn_agent_process(lambda _: client, *get_fast_agent_cmd()) as (
        connection,
        _process,
    ):
        # Initialize with filesystem support enabled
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

        # Call read_text_file
        prompt_text = f'***CALL_TOOL read_text_file {{"path": "{test_path}"}}'
        prompt_response = await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )
        assert prompt_response.stopReason == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Check for tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        # Should have at least one tool_call notification
        assert len(tool_notifications) > 0, "Expected tool call notifications for read_text_file"

        # First notification should be tool_call
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")
        # Title should contain the tool name (format may include server name and args)
        assert "read_text_file" in first_notif.update.title
        assert hasattr(first_notif.update, "status")
        assert first_notif.update.status == "pending"

        # Last notification should be completed
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.status in ["completed", "failed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_acp_filesystem_write_triggers_telemetry() -> None:
    """Test that write_text_file operation triggers tool call notifications."""
    client = TestClient()

    async with spawn_agent_process(lambda _: client, *get_fast_agent_cmd()) as (
        connection,
        _process,
    ):
        # Initialize with filesystem support enabled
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

        # Call write_text_file
        test_path = "/test/telemetry_write.txt"
        test_content = "Content written via telemetry test"
        prompt_text = (
            f'***CALL_TOOL write_text_file {{"path": "{test_path}", "content": "{test_content}"}}'
        )
        prompt_response = await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )
        assert prompt_response.stopReason == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Check for tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        # Should have at least one tool_call notification
        assert len(tool_notifications) > 0, "Expected tool call notifications for write_text_file"

        # First notification should be tool_call
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")
        # Title should contain the tool name (format may include server name and args)
        assert "write_text_file" in first_notif.update.title
        assert hasattr(first_notif.update, "status")
        assert first_notif.update.status == "pending"

        # Last notification should be completed
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.status in ["completed", "failed"]

        # Verify file was actually written
        assert test_path in client.files
        assert client.files[test_path] == test_content


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skip(reason="Terminal execute not supported by passthrough model in test environment")
async def test_acp_terminal_execute_triggers_telemetry() -> None:
    """Test that execute operation triggers tool call notifications."""
    client = TestClient()

    async with spawn_agent_process(lambda _: client, *get_fast_agent_cmd()) as (
        connection,
        _process,
    ):
        # Initialize with terminal support enabled
        init_request = InitializeRequest(
            protocolVersion=1,
            clientCapabilities=ClientCapabilities(
                fs={"readTextFile": False, "writeTextFile": False},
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

        # Call execute (terminal command)
        prompt_text = '***CALL_TOOL execute {"command": "echo test"}'
        await connection.prompt(
            PromptRequest(sessionId=session_id, prompt=[text_block(prompt_text)])
        )

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Check for tool_call notifications
        tool_notifications = [
            n
            for n in client.notifications
            if hasattr(n.update, "sessionUpdate")
            and n.update.sessionUpdate in ["tool_call", "tool_call_update"]
        ]

        # Should have at least one tool_call notification
        assert len(tool_notifications) > 0, "Expected tool call notifications for execute"

        # First notification should be tool_call
        first_notif = tool_notifications[0]
        assert first_notif.update.sessionUpdate == "tool_call"
        assert hasattr(first_notif.update, "toolCallId")
        assert hasattr(first_notif.update, "title")
        # Title should contain the tool name (format may include server name and args)
        assert "execute" in first_notif.update.title
        assert hasattr(first_notif.update, "status")
        assert first_notif.update.status == "pending"

        # Last notification should be completed
        if len(tool_notifications) > 1:
            last_notif = tool_notifications[-1]
            assert last_notif.update.status in ["completed", "failed"]
