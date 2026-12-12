"""Tests for how `DaemonClient` waits when a reply is late.

Uses real ZMQ sockets throughout — no mocking of the transport
layer.  Budgets and the liveness interval are constructor
arguments, so a daemon "too slow to answer" is a handler that
sleeps for 150 ms.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest
import structlog
import zmq
from pytest_mock import MockerFixture

from rbtr.daemon.client import DaemonClient
from rbtr.daemon.messages import CurrentWorkspace, ErrorCode, StatusRequest, StatusResponse
from rbtr.daemon.server import Daemon
from rbtr.daemon.status import write_status
from rbtr.errors import DaemonBusyError
from rbtr.index.index import Index


@pytest.fixture
def silent_endpoint(runtime_dir: Path) -> Generator[Path]:
    """A real ZMQ ROUTER that receives but never replies.

    Simulates the real-world failure mode: the daemon process
    is alive (PID in the status file) but not responding in
    time.  ROUTER is used instead of REP because REP has its
    own send/recv state machine; ROUTER can silently absorb
    requests.
    """
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    endpoint = f"ipc://{runtime_dir / 'daemon.rpc'}"
    sock.bind(endpoint)
    write_status(
        runtime_dir,
        pid=os.getpid(),
        rpc=endpoint,
        pub=f"ipc://{runtime_dir / 'daemon.pub'}",
        version="test",
    )
    yield runtime_dir
    sock.setsockopt(zmq.LINGER, 0)
    sock.close()
    ctx.term()


@pytest.fixture
def dead_daemon_endpoint(silent_endpoint: Path) -> Path:
    """`silent_endpoint`, with the status file naming a dead PID.

    The PID is a subprocess that has already exited, so it is
    dead for certain rather than by assumption.
    """
    corpse = subprocess.Popen([sys.executable, "-c", ""])
    corpse.wait(timeout=30)
    write_status(
        silent_endpoint,
        pid=corpse.pid,
        rpc=f"ipc://{silent_endpoint / 'daemon.rpc'}",
        pub=f"ipc://{silent_endpoint / 'daemon.pub'}",
        version="test",
    )
    return silent_endpoint


def test_a_late_reply_is_waited_for_not_asked_for_again(
    running_daemon: Daemon,
    fake_repo: str,
    log_output: structlog.testing.LogCapture,
    seeded_index: Index,
    mocker: MockerFixture,
) -> None:
    """A daemon slower than one liveness interval is waited for.

    The handler sleeps past the interval at which the client
    re-checks that the daemon is alive.  The client keeps
    waiting on the same socket, so the daemon serves the
    request once: re-sending would make a busy daemon do the
    same work twice over.
    """
    calls = 0

    disk_size = seeded_index.disk_size_bytes

    def slow() -> int:
        nonlocal calls
        calls += 1
        time.sleep(0.15)
        return disk_size()

    mocker.patch.object(seeded_index, "disk_size_bytes", side_effect=slow)

    with DaemonClient(
        running_daemon.runtime_dir,
        wait_budget_s=5.0,
        liveness_interval_s=0.05,
    ) as client:
        resp = client.send(StatusRequest(workspace=CurrentWorkspace(repo_path=fake_repo)))

    assert isinstance(resp, StatusResponse)
    assert calls == 1, f"the daemon served the request {calls} times"
    slow_replies = [e for e in log_output.entries if e["event"] == "daemon_slow_reply"]
    assert not slow_replies, f"a reply well inside the budget warned {len(slow_replies)} times"


@pytest.mark.parametrize(
    "liveness_interval_s",
    [0.05, 0.25],
    ids=["checks-often", "first-check-after-the-deadline"],
)
def test_waiting_stops_when_the_budget_is_spent(
    silent_endpoint: Path,
    fake_repo: str,
    log_output: structlog.testing.LogCapture,
    liveness_interval_s: float,
) -> None:
    """A live daemon that never answers exhausts the budget.

    It says so once on the way, rather than on every check: the
    waiting is routine, a request halfway through its caller's
    patience is not.  A check that comes after the deadline still
    says so: half the budget went by before it.
    """
    with (
        DaemonClient(
            silent_endpoint,
            wait_budget_s=0.2,
            liveness_interval_s=liveness_interval_s,
        ) as client,
        pytest.raises(DaemonBusyError),
    ):
        client.send(StatusRequest(workspace=CurrentWorkspace(repo_path=fake_repo)))

    slow_replies = [e for e in log_output.entries if e["event"] == "daemon_slow_reply"]
    assert len(slow_replies) == 1, f"warned {len(slow_replies)} times for one request"


def test_a_daemon_that_never_answers_is_reported_busy(
    silent_endpoint: Path, fake_repo: str
) -> None:
    with (
        DaemonClient(silent_endpoint, wait_budget_s=0.2, liveness_interval_s=0.05) as client,
        pytest.raises(DaemonBusyError) as caught,
    ):
        client.send(StatusRequest(workspace=CurrentWorkspace(repo_path=fake_repo)))
    assert ErrorCode(caught.value.error_code) is ErrorCode.DAEMON_BUSY


def test_a_dead_daemon_is_not_waited_for(
    dead_daemon_endpoint: Path,
    fake_repo: str,
) -> None:
    """Waiting ends as soon as the daemon's process is gone.

    The endpoint still absorbs the request, so nothing but the
    PID says the daemon has died.  The client must notice on
    its first liveness check rather than spending the budget.
    """
    t0 = time.monotonic()
    with (
        DaemonClient(
            dead_daemon_endpoint,
            wait_budget_s=30.0,
            liveness_interval_s=0.05,
        ) as client,
        pytest.raises(DaemonBusyError),
    ):
        client.send(StatusRequest(workspace=CurrentWorkspace(repo_path=fake_repo)))

    assert time.monotonic() - t0 < 1.0, "waited on a daemon that was not running"
