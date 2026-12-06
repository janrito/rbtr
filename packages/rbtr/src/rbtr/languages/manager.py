"""Language plugin manager.

Collects `LanguageRegistration` instances from all plugins,
builds lookup tables, and provides the public API for language
detection, grammar loading, and import metadata extraction.

The manager is a singleton accessed via `get_manager`. All
languages are discovered from the `rbtr.languages` entry-point
group; each entry point resolves to a `LanguageRegistration`.

Example usage::

    from rbtr.languages.manager import get_manager

    mgr = get_manager()

    # Detect language from a file path.
    lang_id = mgr.detect_language("src/app.py")  # "python"

    # Load the tree-sitter grammar.
    grammar = mgr.grammar("python")

    # Get the registration for inspection.
    reg = mgr.get_registration("python")
    assert reg is not None
    assert reg.extraction is not None
"""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import PurePosixPath

import dataframely as dy
import structlog
from tree_sitter import Language

from rbtr.config import config
from rbtr.domain.edge_frames import LanguageResolutionRow
from rbtr.errors import MissingLanguagePluginsError, RbtrError
from rbtr.languages.plaintext import plaintext
from rbtr.languages.registration import LanguageRegistration
from rbtr.languages.resolution import language_resolutions

log = structlog.get_logger(__name__)


class LanguageManager:
    """Central registry for language plugins.

    Use `get_manager` to obtain the cached singleton instead
    of constructing directly.

    Languages are discovered from the `rbtr.languages` entry-point
    group; each entry point resolves to a `LanguageRegistration`, and
    a duplicate language id raises `RbtrError`.

    Example — checking what's registered::

        mgr = get_manager()
        for lang_id in mgr.all_language_ids():
            reg = mgr.get_registration(lang_id)
            has_extraction = reg.extraction is not None if reg else False
            print(f"{lang_id}: extraction={has_extraction}")
    """

    def __init__(self) -> None:
        self._registrations: dict[str, LanguageRegistration] = {}
        # Each extension's claimants, in sort order.
        self._ext_map: dict[str, tuple[str, ...]] = {}
        self._filename_map: dict[str, str] = {}
        self._grammar_cache: dict[str, Language | None] = {}
        self._distributions: dict[str, tuple[str, str]] = {}
        self._resolutions: dy.DataFrame[LanguageResolutionRow] | None = None
        self.collect_registrations()

    def collect_registrations(self) -> None:
        """Discover registrations from the `rbtr.languages` entry-point group.

        Each entry point resolves to a `LanguageRegistration` value. A
        plugin whose module fails to import is logged and skipped, so one
        broken plugin cannot disable the rest. Two plugins claiming the
        same language id is a conflict and raises `RbtrError`.
        """
        for ep in importlib.metadata.entry_points(group="rbtr.languages"):
            try:
                reg = ep.load()
            except Exception:  # a broken plugin must not sink the rest
                log.warning("language_plugin_load_failed", entry_point=ep.name, exc_info=True)
                continue
            self.add(reg)
            dist = getattr(ep, "dist", None)
            if dist is not None:
                self._distributions[reg.id] = (dist.name, dist.version)

    def add(self, registration: LanguageRegistration) -> None:
        """Hold *registration* beside the others: its id, extensions and file names reach it.

        A second registration of one id is a conflict and raises `RbtrError`.
        """
        if registration.id in self._registrations:
            msg = f"duplicate language id {registration.id!r}"
            raise RbtrError(msg)
        self._registrations[registration.id] = registration
        self._resolutions = None
        for ext in registration.extensions:
            self._ext_map[ext] = tuple(sorted({*self._ext_map.get(ext, ()), registration.id}))
        for name in registration.filenames:
            self._filename_map[name] = registration.id

    @contextmanager
    def limited_to(self, *registrations: LanguageRegistration) -> Iterator[None]:
        """Hold *registrations* and plaintext for the `with` block, as a test loads only the languages it names.

        Plaintext is held as installed builds always hold it, unless
        *registrations* names its own: it claims no file, and a file no
        other language claims is read as plaintext.

        On exit the manager is as it was: every installed language, the
        extensions and file names each claims, and the grammars it had
        loaded.
        """
        held = (
            self._registrations,
            self._ext_map,
            self._filename_map,
            self._grammar_cache,
        )
        self._registrations, self._ext_map, self._filename_map, self._grammar_cache = {}, {}, {}, {}
        try:
            named = {registration.id for registration in registrations}
            fallback = () if plaintext.id in named else (plaintext,)
            for registration in (*fallback, *registrations):
                self.add(registration)
            yield
        finally:
            self._registrations, self._ext_map, self._filename_map, self._grammar_cache = held
            self._resolutions = None

    def detect_language(self, file_path: str) -> str | None:
        """Detect the language of a file from its extension or filename.

        Tries filename first (for files like `.bashrc`), then
        falls back to extension.  An extension several languages claim
        (`claimants`) names none: content decides.

        Examples:

            `detect_language("src/app.py")` → `"python"`
            `detect_language(".bashrc")` → `"bash"`
            `detect_language("styles.css")` → `"css"`
            `detect_language("README")` → `None`
        """
        p = PurePosixPath(file_path)
        if p.name in self._filename_map:
            return self._filename_map[p.name]
        match self._ext_map.get(p.suffix, ()):
            case (language_id,):
                return language_id
            case _:
                return None

    def claimants(self, file_path: str) -> tuple[str, ...]:
        """The languages that claim *file_path*'s extension, in sort order; empty for none."""
        return self._ext_map.get(PurePosixPath(file_path).suffix, ())

    def detect_language_by_content(
        self, text: str, among: Collection[str] | None = None
    ) -> str | None:
        """The language whose `content_signals` match the start of *text* most often.

        For a file whose path names no language; the first
        `config.content_sniff_chars` characters are read.  *among*, when
        given, are the only languages considered.  A tie is won by the
        language id first in sort order; `None` when no signal matches.
        """
        sample = text[: config.content_sniff_chars]
        counts = {
            language_id: sum(len(signal.findall(sample)) for signal in reg.content_signals)
            for language_id, reg in sorted(self._registrations.items())
            if among is None or language_id in among
        }
        best = max(counts, key=counts.__getitem__, default=None)
        return best if best is not None and counts[best] > 0 else None

    def get_registration(self, language_id: str) -> LanguageRegistration | None:
        """Return the registration for *language_id*, or `None`."""
        return self._registrations.get(language_id)

    def grammar(self, language_id: str) -> Language | None:
        """Return the tree-sitter grammar (`Language`) for *language_id*.

        `None` if:

        - No registration exists for *language_id*.
        - The registration has neither `grammar_module` nor `grammar_factory`.
        - The grammar package is not installed.

        Results are cached — repeated calls return the same object.

        Examples:

            `grammar("python")` → `Language` (if installed)
            `grammar("plaintext")` → `None` (no grammar)
        """
        if language_id in self._grammar_cache:
            return self._grammar_cache[language_id]

        reg = self._registrations.get(language_id)
        if reg is None:
            self._grammar_cache[language_id] = None
            return None

        try:
            if reg.grammar_factory is not None:
                self._grammar_cache[language_id] = reg.grammar_factory()
            elif reg.grammar_module is not None:
                mod = importlib.import_module(reg.grammar_module)
                lang_fn = getattr(mod, reg.grammar_entry)
                self._grammar_cache[language_id] = Language(lang_fn())
            else:
                self._grammar_cache[language_id] = None
        except (ImportError, AttributeError, OSError):
            self._grammar_cache[language_id] = None

        return self._grammar_cache[language_id]

    def registrations(self) -> list[LanguageRegistration]:
        """Every installed language's registration."""
        return list(self._registrations.values())

    def resolutions(self) -> dy.DataFrame[LanguageResolutionRow]:
        """Every held language's resolution, without manifests; built once until the languages change."""
        if self._resolutions is None:
            self._resolutions = language_resolutions(self.registrations())
        return self._resolutions

    def all_language_ids(self) -> list[str]:
        """Return all registered language IDs."""
        return list(self._registrations)

    def require_languages_loaded(self, languages: Iterable[str], *, allow_missing: bool) -> None:
        """Fail if any of *languages* has no plugin loaded in this process.

        *languages* are the languages the index already holds chunks
        for.  A rebuild that re-extracts them without their plugin
        produces raw chunks and churns the store's embeddings, so this
        raises `MissingLanguagePluginsError` -- unless *allow_missing*
        overrides it, in which case it only warns.  Called once at
        process start (daemon boot, inline build), never per build.
        """
        missing = {lang for lang in languages if lang not in self._registrations}
        if not missing:
            return
        if allow_missing:
            log.warning("index_languages_not_loaded", missing=sorted(missing), forced=True)
            return
        raise MissingLanguagePluginsError(missing=missing)

    def distribution(self, language_id: str) -> tuple[str, str] | None:
        """Return the `(package, version)` that ships *language_id*, or `None`.

        Read from the `rbtr.languages` entry point at discovery time — the
        packaging complement to the registration (which carries
        `extraction_serial`). `None` for a registration injected without
        distribution metadata (e.g. in tests), never for a real install.
        """
        return self._distributions.get(language_id)


@lru_cache(1)
def get_manager() -> LanguageManager:
    """Return the cached singleton `LanguageManager`.

    Created on first call and reused thereafter.
    """
    return LanguageManager()
