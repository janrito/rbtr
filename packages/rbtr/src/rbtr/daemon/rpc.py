"""Receive client requests, execute supplied handlers and return their replies."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from typing import ClassVar, Never, Protocol, get_type_hints
from uuid import uuid4

import duckdb
import structlog
import zmq
import zmq.asyncio
from pydantic import BaseModel, ValidationError

from rbtr.config import config
from rbtr.daemon.messages import (
    ErrorCode,
    ErrorResponse,
    OkResponse,
    Request,
    Response,
    ShutdownRequest,
    repo_path_holder,
    request_adapter,
)
from rbtr.errors import IndexNotBuiltError, RbtrError
from rbtr.git import normalise_repo_path
from rbtr.logging import elapsed_ms

log = structlog.get_logger(__name__)


class RpcResource(Enum):
    """The resource a request holds for its whole handler call.

    READ takes one of `max_concurrent_reads` slots; GPU takes the supplied GPU
    lock; WRITE takes the supplied writer semaphore.
    """

    READ = auto()
    GPU = auto()
    WRITE = auto()


class Handler[R](Protocol):
    """Answers requests of type `R` on an executor thread, holding `resource` while it runs."""

    resource: ClassVar[RpcResource]

    def __call__(self, request: R, /) -> Response: ...


def request_type(handler: type[Handler[Never]]) -> type[BaseModel]:
    """The request type the handler class *handler* answers: its `__call__`'s parameter's annotation."""
    parameter = list(inspect.signature(handler.__call__).parameters)[1]
    answered: type[BaseModel] = get_type_hints(handler.__call__)[parameter]
    return answered


def _format_validation_error(exc: ValidationError) -> str:
    """Return field paths, validation messages and shortened received values."""
    lines: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "(root)"
        received = repr(err.get("input"))
        if len(received) > 120:
            received = f"{received[:117]}..."
        lines.append(f"  - {loc}: {err['msg']} (received: {received})")
    body = "\n".join(lines) or "  - (no detail)"
    return f"Invalid request arguments:\n{body}"


class RPC:
    """Answer clients through supplied synchronous request handlers.

    Make it on the event loop that serves it, once: it binds its request
    socket at once, so a client may connect as soon as it exists. The context
    and GPU/write controls remain caller-owned; RPC owns its request socket.
    After setting `stop`, await `serve` before calling `close` on that loop
    and disposing of the context.
    """

    def __init__(
        self,
        context: zmq.asyncio.Context,
        endpoint: str,
        *,
        handlers: Sequence[Handler[Never]],
        gpu_lock: asyncio.Lock,
        write_sem: asyncio.Semaphore,
        index_error: Callable[[IndexNotBuiltError], ErrorResponse],
        stop: threading.Event,
        on_write: Callable[[], None],
    ) -> None:
        """Configure handlers, shared resources and serving callbacks.

        `handlers` answer one request type each, read from their `__call__`;
        two for one type raise `ValueError`. Supply the same GPU/write locks
        used by other work sharing those resources.

        Callbacks have these contracts:

        - `index_error(error)` returns an `ErrorResponse` for a missing index.
          It runs on the handler's pool thread, with its resource still held.
        - `on_write()` runs on that loop after a `WRITE` handler returns a
          reply that is not an error, after its resource is released and
          before the reply. Calls in quick succession must be cheap.

        Loop callbacks must return promptly.
        """
        self._handlers: dict[type[BaseModel], Handler[Never]] = {}
        for handler in handlers:
            answered = request_type(type(handler))
            if answered in self._handlers:
                msg = f"Two handlers answer {answered.__name__}."
                raise ValueError(msg)
            self._handlers[answered] = handler
        self._on_write = on_write
        self._index_error = index_error
        # Shared with the caller: set by it from any thread, by a
        # `ShutdownRequest`, or when serving ends; RPC stops accepting once set.
        self._stop = stop
        # Each request is a task, waiting for its resource's limit and then
        # running its handler on `_pool`. A request holds its limit before it
        # is submitted, so at most `max_concurrent_reads + 2` run at once and
        # none waits for a thread.
        self._limits: dict[RpcResource, asyncio.Lock | asyncio.Semaphore] = {
            RpcResource.READ: asyncio.Semaphore(config.max_concurrent_reads),
            RpcResource.GPU: gpu_lock,
            RpcResource.WRITE: write_sem,
        }
        self._pool = ThreadPoolExecutor(
            max_workers=config.max_concurrent_reads + 2, thread_name_prefix="rbtr-rpc"
        )
        self._requests: set[asyncio.Task[None]] = set()
        # A reply that could not be sent; it stops serving, and `serve` raises it.
        self._failure: Exception | None = None
        # Contexts are shareable; PyZMQ sockets are created, used and closed
        # on their owning loop, so RPC is made on the loop that serves it.
        router: zmq.asyncio.Socket = context.socket(zmq.ROUTER)
        try:
            router.setsockopt(zmq.ROUTER_MANDATORY, 1)
            router.setsockopt(zmq.LINGER, 0)
            router.bind(endpoint)
        except BaseException:
            router.close()
            raise
        self._router = router

    def close(self) -> None:
        """Close the request socket and the thread pool on its loop after `serve`; repeated calls are safe."""
        self._router.close()
        self._pool.shutdown()

    async def serve(self) -> None:
        """Answer requests until stop; leave the socket open for `close`.

        On stop, requests still waiting for their resource reply
        `shutting_down`; running handlers finish and reply before shutdown is
        acknowledged. Handler errors become responses; a transport failure ends
        serving with that exception.
        """
        router = self._router
        shutdown_envelope: list[bytes] | None = None
        try:
            while not self._stop.is_set():
                if not await router.poll(timeout=100):
                    continue
                frames = await router.recv_multipart()
                try:
                    delimiter = frames.index(b"")
                except ValueError:
                    log.warning("rpc_invalid_envelope")
                    continue
                envelope = frames[: delimiter + 1]
                if delimiter == 0:
                    log.warning("rpc_invalid_envelope")
                    continue
                if len(frames) != delimiter + 2:
                    await self._reply(
                        router,
                        envelope,
                        ErrorResponse(
                            code=ErrorCode.INVALID_REQUEST, message="Expected one request body."
                        ),
                    )
                    continue
                try:
                    request = request_adapter.validate_json(frames[-1])
                except ValidationError as exc:
                    await self._reply(
                        router,
                        envelope,
                        ErrorResponse(
                            code=ErrorCode.INVALID_REQUEST,
                            message=_format_validation_error(exc),
                        ),
                    )
                    continue
                if isinstance(request, ShutdownRequest):
                    shutdown_envelope = envelope
                    self._stop.set()
                    break
                handler = self._handlers.get(type(request))
                if handler is None:
                    await self._reply(
                        router,
                        envelope,
                        ErrorResponse(
                            code=ErrorCode.INVALID_REQUEST,
                            message=f"No handler for kind: {request.kind}",
                        ),
                    )
                    continue
                task = asyncio.create_task(self._answer(envelope, request, handler))
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)
        finally:
            self._stop.set()
            requests = list(self._requests)
            for task in requests:
                task.cancel()
            await asyncio.gather(*requests)
            if self._failure is not None:
                raise self._failure
            if shutdown_envelope is not None:
                await self._reply(router, shutdown_envelope, OkResponse())

    async def _reply(
        self, router: zmq.asyncio.Socket, envelope: list[bytes], response: Response
    ) -> None:
        try:
            # PyZMQ sockets stay on their owning event loop. A missing or
            # non-reading peer must not hold a request or shutdown open.
            await router.send_multipart(
                [*envelope, response.model_dump_json().encode()], flags=zmq.DONTWAIT
            )
        except zmq.ZMQError as exc:
            if exc.errno not in (zmq.EHOSTUNREACH, zmq.EAGAIN):
                raise
            log.warning("rpc_reply_unavailable", errno=exc.errno)

    async def _answer(
        self, envelope: list[bytes], request: Request, handler: Handler[Never]
    ) -> None:
        """Answer one request under its handler's resource, on the loop.

        Shutdown cancels every request: one still waiting for its resource
        replies `shutting_down`; one whose handler runs waits for it and
        replies as usual. A reply that cannot be sent stops serving.
        """
        context: dict[str, str] = {"request_id": uuid4().hex[:8], "kind": request.kind}
        if (holder := repo_path_holder(request)) is not None:
            context["repo"] = holder.repo_path
        with structlog.contextvars.bound_contextvars(**context):
            limit = self._limits[handler.resource]
            response: Response = ErrorResponse(
                code=ErrorCode.SHUTTING_DOWN, message="Daemon is shutting down."
            )
            try:
                await limit.acquire()
            except asyncio.CancelledError:
                pass
            else:
                try:
                    # Nothing is awaited between this check and the submission.
                    if not self._stop.is_set():
                        # A copy of this context, as `asyncio.to_thread` makes,
                        # so the request's log fields reach the handler.
                        running = asyncio.get_running_loop().run_in_executor(
                            self._pool,
                            contextvars.copy_context().run,
                            self._respond,
                            request,
                            handler,
                        )
                        try:
                            response = await asyncio.shield(running)
                        except asyncio.CancelledError:
                            response = await running
                finally:
                    limit.release()
                if handler.resource is RpcResource.WRITE and not isinstance(
                    response, ErrorResponse
                ):
                    self._on_write()
            try:
                await self._reply(self._router, envelope, response)
            except Exception as exc:
                log.exception("task_failed", task="rpc")
                self._failure = exc
                self._stop.set()

    def _respond(self, request: Request, handler: Handler[Never]) -> Response:
        """Run *handler* on *request*, on a pool thread with its resource held, and map its errors to replies."""
        t0 = time.perf_counter()
        try:
            holder = repo_path_holder(request)
            if holder is not None and holder.repo_path is not None:
                try:
                    holder.repo_path = normalise_repo_path(holder.repo_path)
                except RbtrError as exc:
                    # A client whose cwd is not a git repo gets an error;
                    # the daemon keeps serving every other repo.
                    log.warning("request_rejected", kind=request.kind, error=str(exc))
                    return ErrorResponse(code=ErrorCode.REPO_NOT_FOUND, message=str(exc))
                structlog.contextvars.bind_contextvars(repo=holder.repo_path)
            response: Response = handler(request)  # type: ignore[arg-type]  # the table holds, under type(request), the handler whose __call__ takes it
        except IndexNotBuiltError as exc:
            response = self._index_error(exc)
            if response.code is not ErrorCode.INDEX_IN_PROGRESS:
                log.warning("handler_error", error=str(exc), elapsed_ms=elapsed_ms(t0))
            return response
        except RbtrError as exc:
            log.warning("handler_error", error=str(exc), elapsed_ms=elapsed_ms(t0))
            return ErrorResponse(code=ErrorCode(exc.error_code), message=str(exc))
        except duckdb.OutOfMemoryException as exc:
            log.warning("handler_error", error=str(exc), elapsed_ms=elapsed_ms(t0))
            return ErrorResponse(code=ErrorCode.OUT_OF_MEMORY, message=str(exc))
        except Exception as exc:
            log.exception("handler_error", elapsed_ms=elapsed_ms(t0))
            return ErrorResponse(code=ErrorCode.INTERNAL, message=str(exc))
        log.info("request_complete", elapsed_ms=elapsed_ms(t0))
        return response
