"""Cases for daemon protocol message routing and roundtrip.

Each case returns a `MessageScenario` — pure declarative data
describing a raw JSON payload, which `TypeAdapter` to validate it
against, the expected model type, and field-level checks.

No I/O, no helpers, no imports beyond the message models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import TypeAdapter
from pytest_cases import case

from rbtr.daemon.messages import (
    AutoRebuildNotification,
    ChangedSymbolsRequest,
    ChangedSymbolsResponse,
    CurrentSnapshot,
    CurrentWorkspace,
    CurrentWorkspaceGc,
    EmbedEndedNotification,
    ErrorCode,
    ErrorResponse,
    EveryWorkspace,
    EveryWorkspaceGc,
    ExcludeKinds,
    FindRefsRequest,
    FindRefsResponse,
    ForgetRequest,
    ForgetResponse,
    GcRequest,
    GcResponse,
    IncludeKinds,
    IndexErrorNotification,
    ListSymbolsRequest,
    ListSymbolsResponse,
    Notification,
    OkResponse,
    OpinionListRequest,
    OpinionRecordRequest,
    OpinionRetractRequest,
    ProgressNotification,
    ReadSymbolRequest,
    ReadSymbolResponse,
    ReadyNotification,
    Request,
    Response,
    SearchRequest,
    SearchResponse,
    ShutdownRequest,
    StatusRequest,
    StatusResponse,
    UnwatchRequest,
    UnwatchResponse,
    UnwatchStaleRequest,
    WatchRequest,
    WatchResponse,
    WatchSetResponse,
    notification_adapter,
    request_adapter,
    response_adapter,
)
from rbtr.domain.models import ChunkKind, GcMode
from rbtr.domain.opinion import OpinionState, Origin
from rbtr.index.progress import EmbedOutcome


@dataclass(frozen=True)
class MessageScenario:
    """Declarative description of a message routing test."""

    raw: bytes
    adapter: TypeAdapter[Request] | TypeAdapter[Response] | TypeAdapter[Notification]
    expected_type: type
    checks: dict[str, object] = field(default_factory=dict)


@case(tags=["request"])
def case_shutdown() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"shutdown"}',
        adapter=request_adapter,
        expected_type=ShutdownRequest,
    )


@case(tags=["request"])
def case_build_index_defaults() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"watch","repo_path":"/r"}',
        adapter=request_adapter,
        expected_type=WatchRequest,
        checks={"refs": ["HEAD"]},
    )


@case(tags=["request"])
def case_build_index_two_refs() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"watch","repo_path":"/r","refs":["main","HEAD"]}',
        adapter=request_adapter,
        expected_type=WatchRequest,
        checks={"refs": ["main", "HEAD"]},
    )


@case(tags=["request"])
def case_search_defaults() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"search","workspace":{"kind":"current","repo_path":"/r"},"query":"config"}',
        adapter=request_adapter,
        expected_type=SearchRequest,
        checks={"query": "config", "limit": 10, "workspace": CurrentSnapshot(repo_path="/r")},
    )


@case(tags=["request"])
def case_read_symbol() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"read_symbol","repo_path":"/r","symbol":"HttpClient"}',
        adapter=request_adapter,
        expected_type=ReadSymbolRequest,
        checks={"symbol": "HttpClient", "ref": None},
    )


@case(tags=["request"])
def case_read_symbol_file_paths_absolute() -> MessageScenario:
    """An absolute scoping path is normalised to repo-root-relative."""
    return MessageScenario(
        raw=b'{"kind":"read_symbol","repo_path":"/r","symbol":"x","file_paths":["/r/src/config.py"]}',
        adapter=request_adapter,
        expected_type=ReadSymbolRequest,
        checks={"file_paths": ["src/config.py"]},
    )


@case(tags=["request"])
def case_read_symbol_file_paths_dot_prefixed() -> MessageScenario:
    """A `./`-prefixed scoping path is stripped to repo-root-relative."""
    return MessageScenario(
        raw=b'{"kind":"read_symbol","repo_path":"/r","symbol":"x","file_paths":["./src/config.py"]}',
        adapter=request_adapter,
        expected_type=ReadSymbolRequest,
        checks={"file_paths": ["src/config.py"]},
    )


@case(tags=["request"])
def case_read_symbol_file_paths_double_encoded() -> MessageScenario:
    """A JSON-array delivered as a one-element string list is decoded."""
    return MessageScenario(
        raw=(
            b'{"kind":"read_symbol","repo_path":"/r","symbol":"x",'
            b'"file_paths":["[\\"src/config.py\\"]"]}'
        ),
        adapter=request_adapter,
        expected_type=ReadSymbolRequest,
        checks={"file_paths": ["src/config.py"]},
    )


@case(tags=["request"])
def case_read_symbol_file_paths_bare_json_string() -> MessageScenario:
    """A JSON-array delivered as a bare string is decoded."""
    return MessageScenario(
        raw=(
            b'{"kind":"read_symbol","repo_path":"/r","symbol":"x",'
            b'"file_paths":"[\\"src/config.py\\"]"}'
        ),
        adapter=request_adapter,
        expected_type=ReadSymbolRequest,
        checks={"file_paths": ["src/config.py"]},
    )


@case(tags=["request"])
def case_search_keywords_double_encoded() -> MessageScenario:
    """`keywords` shares the JSON-encoded-string decoding."""
    return MessageScenario(
        raw=b'{"kind":"search","workspace":{"kind":"current","repo_path":"/r"},"query":"q",\
"keywords":["[\\"a\\", \\"b\\"]"]}',
        adapter=request_adapter,
        expected_type=SearchRequest,
        checks={"keywords": ["a", "b"]},
    )


@case(tags=["request"])
def case_index_refs_double_encoded() -> MessageScenario:
    """`refs` shares the JSON-encoded-string decoding."""
    return MessageScenario(
        raw=b'{"kind":"watch","repo_path":"/r","refs":["[\\"main\\", \\"HEAD\\"]"]}',
        adapter=request_adapter,
        expected_type=WatchRequest,
        checks={"refs": ["main", "HEAD"]},
    )


@case(tags=["request"])
def case_find_refs_file_paths_absolute() -> MessageScenario:
    """`find_refs` shares the same path normalisation as `read_symbol`."""
    return MessageScenario(
        raw=b'{"kind":"find_refs","repo_path":"/r","symbol":"x","file_paths":["/r/src/app.py"]}',
        adapter=request_adapter,
        expected_type=FindRefsRequest,
        checks={"file_paths": ["src/app.py"]},
    )


@case(tags=["request"])
def case_changed_symbols_file_paths_absolute() -> MessageScenario:
    """`changed_symbols` shares the same path normalisation."""
    return MessageScenario(
        raw=(
            b'{"kind":"changed_symbols","repo_path":"/r","base":"a","head":"b",'
            b'"file_paths":["/r/src/app.py"]}'
        ),
        adapter=request_adapter,
        expected_type=ChangedSymbolsRequest,
        checks={"file_paths": ["src/app.py"]},
    )


@case(tags=["request"])
def case_list_symbols() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"list_symbols","repo_path":"/r","file_path":"src/app.py"}',
        adapter=request_adapter,
        expected_type=ListSymbolsRequest,
        checks={"file_path": "src/app.py"},
    )


@case(tags=["request"])
def case_list_symbols_including_kinds() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"list_symbols","repo_path":"/r","file_path":"a.py","kinds":{"include":["class","method"]}}',
        adapter=request_adapter,
        expected_type=ListSymbolsRequest,
        checks={"kinds": IncludeKinds(include=[ChunkKind.CLASS, ChunkKind.METHOD])},
    )


@case(tags=["request"])
def case_list_symbols_excluding_kinds() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"list_symbols","repo_path":"/r","file_path":"a.py","kinds":{"exclude":["import"]}}',
        adapter=request_adapter,
        expected_type=ListSymbolsRequest,
        checks={"kinds": ExcludeKinds(exclude=[ChunkKind.IMPORT])},
    )


@case(tags=["request"])
def case_list_symbols_file_path_absolute() -> MessageScenario:
    """`list_symbols` normalises its one path as the others do their list."""
    return MessageScenario(
        raw=b'{"kind":"list_symbols","repo_path":"/r","file_path":"/r/src/app.py"}',
        adapter=request_adapter,
        expected_type=ListSymbolsRequest,
        checks={"file_path": "src/app.py"},
    )


@case(tags=["request"])
def case_list_symbols_file_path_dot_slash() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"list_symbols","repo_path":"/r","file_path":"./src/app.py"}',
        adapter=request_adapter,
        expected_type=ListSymbolsRequest,
        checks={"file_path": "src/app.py"},
    )


@case(tags=["request"])
def case_find_refs() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"find_refs","repo_path":"/r","symbol":"load_config"}',
        adapter=request_adapter,
        expected_type=FindRefsRequest,
        checks={"symbol": "load_config"},
    )


@case(tags=["request"])
def case_changed_symbols() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"changed_symbols","repo_path":"/r","base":"abc","head":"def"}',
        adapter=request_adapter,
        expected_type=ChangedSymbolsRequest,
        checks={"base": "abc", "head": "def"},
    )


@case(tags=["request"])
def case_status() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"status","workspace":{"kind":"current","repo_path":"/r"}}',
        adapter=request_adapter,
        expected_type=StatusRequest,
        checks={"workspace": CurrentWorkspace(repo_path="/r")},
    )


@case(tags=["request"])
def case_gc() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"gc","workspace":{"kind":"current","repo_path":"/r","mode":"head_only"}}',
        adapter=request_adapter,
        expected_type=GcRequest,
        checks={
            "workspace": CurrentWorkspaceGc(repo_path="/r", mode=GcMode.HEAD_ONLY),
            "dry_run": False,
        },
    )


@case(tags=["request"])
def case_gc_every_repo() -> MessageScenario:
    """Reclaiming across every registered repo names none."""
    return MessageScenario(
        raw=b'{"kind":"gc","workspace":{"kind":"every","mode":"watched"}}',
        adapter=request_adapter,
        expected_type=GcRequest,
        checks={"workspace": EveryWorkspaceGc(mode=GcMode.WATCHED), "dry_run": False},
    )


@case(tags=["request"])
def case_unwatch_stale_everywhere() -> MessageScenario:
    """Stale refs across every indexed repo."""
    return MessageScenario(
        raw=b'{"kind":"unwatch_stale","workspace":{"kind":"every"}}',
        adapter=request_adapter,
        expected_type=UnwatchStaleRequest,
        checks={"workspace": EveryWorkspace(), "dry_run": False},
    )


@case(tags=["request"])
def case_search_every_repo() -> MessageScenario:
    """A search across every indexed repo carries the query only."""
    return MessageScenario(
        raw=b'{"kind":"search","workspace":{"kind":"every"},"query":"retry"}',
        adapter=request_adapter,
        expected_type=SearchRequest,
        checks={"query": "retry", "limit": 10},
    )


@case(tags=["request"])
def case_status_every_repo() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"status","workspace":{"kind":"every"}}',
        adapter=request_adapter,
        expected_type=StatusRequest,
        checks={"workspace": EveryWorkspace()},
    )


@case(tags=["request"])
def case_unwatch_named_refs() -> MessageScenario:
    """Named refs drop from the watch set of the repo given."""
    return MessageScenario(
        raw=b'{"kind":"unwatch","repo_path":"/r","refs":["main"],"dry_run":true}',
        adapter=request_adapter,
        expected_type=UnwatchRequest,
        checks={"repo_path": "/r", "refs": ["main"], "dry_run": True},
    )


@case(tags=["request"])
def case_forget_repo() -> MessageScenario:
    """Forget a single HEAD-only repo by path."""
    return MessageScenario(
        raw=b'{"kind":"forget","repo_path":"/r"}',
        adapter=request_adapter,
        expected_type=ForgetRequest,
        checks={"repo_path": "/r", "dry_run": False},
    )


@case(tags=["response"])
def case_ok() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"ok"}',
        adapter=response_adapter,
        expected_type=OkResponse,
    )


@case(tags=["response"])
def case_watch_set_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"watch_set","watched":[{"ref":"HEAD","sha":"abc","indexed":false}]}',
        adapter=response_adapter,
        expected_type=WatchSetResponse,
    )


@case(tags=["response"])
def case_error() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"error","code":"internal","message":"boom"}',
        adapter=response_adapter,
        expected_type=ErrorResponse,
        checks={"code": ErrorCode.INTERNAL, "message": "boom"},
    )


@case(tags=["response"])
def case_build_index_response() -> MessageScenario:
    return MessageScenario(
        raw=(b'{"kind":"watch","resolved_refs":["HEAD"],"stats":{},"errors":[]}'),
        adapter=response_adapter,
        expected_type=WatchResponse,
        checks={"resolved_refs": ["HEAD"], "errors": []},
    )


@case(tags=["response"])
def case_search_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"search","results":[],"resolved":{"sha":"abc","source":"head"}}',
        adapter=response_adapter,
        expected_type=SearchResponse,
        checks={"results": []},
    )


@case(tags=["response"])
def case_search_response_with_query_kind() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"search","results":[],"resolved":null,"query_kind":"concept"}',
        adapter=response_adapter,
        expected_type=SearchResponse,
        checks={"query_kind": "concept"},
    )


@case(tags=["response"])
def case_read_symbol_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"read_symbol","chunks":[],"resolved":{"sha":"abc","source":"head"},"file_paths":null}',
        adapter=response_adapter,
        expected_type=ReadSymbolResponse,
        checks={"chunks": []},
    )


@case(tags=["response"])
def case_list_symbols_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"list_symbols","chunks":[],"resolved":{"sha":"abc","source":"head"},"file_path":"a.py"}',
        adapter=response_adapter,
        expected_type=ListSymbolsResponse,
        checks={"chunks": []},
    )


@case(tags=["response"])
def case_find_refs_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"find_refs","refs":[],"resolved":{"sha":"abc","source":"head"},"file_paths":null}',
        adapter=response_adapter,
        expected_type=FindRefsResponse,
        checks={"refs": [], "file_paths": None},
    )


@case(tags=["response"])
def case_changed_symbols_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"changed_symbols","changes":[],"base_sha":"abc","head_sha":"def","file_paths":null}',
        adapter=response_adapter,
        expected_type=ChangedSymbolsResponse,
        checks={"changes": []},
    )


@case(tags=["response"])
def case_status_response_empty() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"status","state":"no_index"}',
        adapter=response_adapter,
        expected_type=StatusResponse,
        checks={"indexed_refs": [], "state": "no_index"},
    )


@case(tags=["response"])
def case_status_response_with_refs() -> MessageScenario:
    return MessageScenario(
        raw=(
            b'{"kind":"status","state":"indexed",'
            b'"indexed_refs":['
            b'{"sha":"abc123","total":50,"embedded":50},'
            b'{"sha":"def456","total":30,"embedded":10}'
            b"]}"
        ),
        adapter=response_adapter,
        expected_type=StatusResponse,
    )


@case(tags=["response"])
def case_gc_response() -> MessageScenario:
    return MessageScenario(
        raw=(
            b'{"kind":"gc","repos_collected":3,"snapshots_dropped":2,'
            b'"file_snapshots_dropped":5,"edges_dropped":3,"chunks_freed":10,'
            b'"elapsed_seconds":0.42,"dry_run":false}'
        ),
        adapter=response_adapter,
        expected_type=GcResponse,
        checks={"snapshots_dropped": 2, "chunks_freed": 10, "repos_collected": 3, "dry_run": False},
    )


@case(tags=["response"])
def case_unwatch_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"unwatch","removed":{"/a":["gone"]},"dry_run":false}',
        adapter=response_adapter,
        expected_type=UnwatchResponse,
        checks={"removed": {"/a": ["gone"]}, "dry_run": False},
    )


@case(tags=["response"])
def case_forget_response() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"forget","forgotten":["/a","/b"],"dry_run":false}',
        adapter=response_adapter,
        expected_type=ForgetResponse,
        checks={"forgotten": ["/a", "/b"], "dry_run": False},
    )


@case(tags=["notification"])
def case_progress() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"progress","work":{"kind":"build","repo_path":"/r","ref":"abc"},"phase":"parsing","current":5,"total":10}',
        adapter=notification_adapter,
        expected_type=ProgressNotification,
        checks={"phase": "parsing", "current": 5, "total": 10},
    )


@case(tags=["notification"])
def case_ready() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"ready","repo_path":"/r","ref":"abc","chunks":100,"embedded":0,"edges":50,"elapsed":1.2}',
        adapter=notification_adapter,
        expected_type=ReadyNotification,
        checks={"ref": "abc", "chunks": 100},
    )


@case(tags=["notification"])
def case_auto_rebuild() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"auto_rebuild","repo_path":"/r","new_ref":"b"}',
        adapter=notification_adapter,
        expected_type=AutoRebuildNotification,
        checks={"new_ref": "b"},
    )


@case(tags=["notification"])
def case_embed_ended() -> MessageScenario:
    return MessageScenario(
        raw=(
            b'{"kind":"embed_ended","repo_path":"/r","ref":"abc","chunks":100,'
            b'"embedded":42,"outcome":"stood_aside"}'
        ),
        adapter=notification_adapter,
        expected_type=EmbedEndedNotification,
        checks={"ref": "abc", "embedded": 42, "outcome": EmbedOutcome.STOOD_ASIDE},
    )


@case(tags=["notification"])
def case_index_error() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"index_error","repo_path":"/r","message":"parse failed"}',
        adapter=notification_adapter,
        expected_type=IndexErrorNotification,
        checks={"message": "parse failed"},
    )


@case(tags=["request"])
def case_opinion_record_defaults() -> MessageScenario:
    """An opinion recorded with no origin was stated directly, in no repo, and supersedes nothing."""
    return MessageScenario(
        raw=(
            b'{"kind":"opinion_record","language":"python",\
"statement":"  Return early.  ","example":"-    if user:\\n+    if not user:\\n"}'
        ),
        adapter=request_adapter,
        expected_type=OpinionRecordRequest,
        checks={
            "statement": "Return early.",
            "origin": Origin.STATED,
            "repo_path": None,
            "supersedes": [],
        },
    )


@case(tags=["request"])
def case_opinion_retract() -> MessageScenario:
    return MessageScenario(
        raw=b'{"kind":"opinion_retract","ids":["a1b2c3d4e5f60718"]}',
        adapter=request_adapter,
        expected_type=OpinionRetractRequest,
        checks={"ids": ["a1b2c3d4e5f60718"]},
    )


@case(tags=["request"])
def case_opinion_list_defaults() -> MessageScenario:
    """A listing with no states lists the live opinions of every language."""
    return MessageScenario(
        raw=b'{"kind":"opinion_list"}',
        adapter=request_adapter,
        expected_type=OpinionListRequest,
        checks={"states": [OpinionState.LIVE], "language": None},
    )
