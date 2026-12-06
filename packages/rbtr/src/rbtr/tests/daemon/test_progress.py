"""Status observes native progress independently of notification delivery."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Generator
from pathlib import Path

import pytest
import zmq
import zmq.asyncio
from pytest_mock import MockerFixture

from rbtr.daemon.messages import (
    ProgressNotification,
    Request,
    Response,
    StatusRequest,
    StatusResponse,
    WatchRequest,
    notification_adapter,
)
from rbtr.daemon.server import Daemon
from rbtr.domain.models import BuildWork
from rbtr.index.index import Index

from .conftest import serving


@pytest.fixture
def delivery_held() -> threading.Event:
    return threading.Event()


@pytest.fixture
def delivery_released() -> Generator[threading.Event]:
    released = threading.Event()
    yield released
    released.set()


@pytest.fixture
def held_delivery(
    second_repo: str,
    delivery_held: threading.Event,
    delivery_released: threading.Event,
    mocker: MockerFixture,
) -> None:
    """Hold the PUB send of `second_repo`'s first `edges` progress until `delivery_released`."""
    send = zmq.asyncio.Socket.send

    async def held(socket: zmq.asyncio.Socket, data: bytes) -> None:
        if socket.type == zmq.PUB and not delivery_held.is_set():
            notification = notification_adapter.validate_json(data)
            if (
                isinstance(notification, ProgressNotification)
                and isinstance(notification.work, BuildWork)
                and notification.work.repo_path == second_repo
                and notification.phase == "edges"
            ):
                delivery_held.set()
                assert await asyncio.to_thread(delivery_released.wait, 20), (
                    "delivery was not released"
                )
        await send(socket, data)

    mocker.patch.object(zmq.asyncio.Socket, "send", held)


@pytest.fixture
def running_daemon(
    runtime_dir: Path,
    empty_index: Index,
    stub_embedding_model: None,
    held_build: None,
    held_delivery: None,
) -> Generator[Daemon]:
    with serving(
        Daemon(runtime_dir, empty_index, idle_poll_interval=60, busy_poll_interval=60)
    ) as daemon:
        yield daemon


def test_status_sees_progress_before_its_notification_is_sent(
    running_daemon: Daemon,
    second_repo: str,
    rpc_send: Callable[[Request], Response],
    write_released: threading.Event,
    delivery_held: threading.Event,
    delivery_released: threading.Event,
) -> None:
    try:
        rpc_send(WatchRequest(repo_path=second_repo))
        assert delivery_held.wait(10), "the build's progress was not sent"
        status = rpc_send(StatusRequest(repo_path=second_repo))
        assert isinstance(status, StatusResponse)
        [job] = status.active
        assert isinstance(job.work, BuildWork)
        assert job.phase == "edges"
        assert (job.current, job.total) == (0, 1)
    finally:
        delivery_released.set()
        write_released.set()
