#!/usr/bin/env python
"""
Unit test: cascor's Sentry init sites never capture frame locals, and both pass the same options.

sentry-sdk 2.x defaults ``include_local_variables`` to ``True``, which snapshots every frame's
locals into each error event. juniper-canopy#683's validation (2026-09-24) found an event
carrying the API-key comparison loop's ``candidate`` -- the real configured key -- because
the SDK's scrubber redacts by NAME, and ``candidate`` is not a name it knows.

cascor initializes Sentry in two places: the service's lifespan (``src/api/app.py``) and the
direct CLI's bootstrap, at import time of ``src/main.py``. Both call cascor's wrapper,
``api.observability.configure_sentry``, which delegates to juniper-observability's
``configure_sentry``. That function never captures frame locals, on either sentry-sdk major, and
has no parameter to turn them back on. Until R15 of juniper-ml's R-OBS-SC-2 follow-ups the CLI
called ``sentry_sdk.init`` itself, with ``include_local_variables=False`` among 2.x options that
sentry-sdk 3.0.0 removed.

So the guards are structural:

- the bootstrap calls the wrapper, and neither it nor any other module under ``src/`` (tests
  aside) calls ``sentry_sdk.init``, which can leave locals on and, on 3.x, raises for 2.x's
  options;
- the lifespan calls the wrapper too, and only the wrapper calls juniper-observability's
  ``configure_sentry``, so no init site can drop cascor's traces rate or profiling options.

The last point is the profiling rule. The SDK keeps one continuous profiler per process, and a
later ``sentry_sdk.init`` can turn profiling off or leave an earlier init's profiler running,
depending on the sentry-sdk release (2.38.0 changed it) and that init's options. A process that
initializes twice must pass the same profiling options each time; one wrapper for every site
does.

A source-level guard, like ``test_cfg_02_sentry_sdk_optional.py``: the bootstrap runs at module
import and only when a DSN is set. ``test_sentry_real_init.py`` runs both sites against the
installed sentry-sdk. The checks read the AST rather than searching for a substring, so a comment
or a string that mentions a call can neither satisfy nor fail them.
"""

import ast
import functools
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[2]
_MAIN_PY = _SRC / "main.py"
_APP_PY = _SRC / "api" / "app.py"
_WRAPPER_PY = _SRC / "api" / "observability.py"
_WRAPPER_MODULE = "api.observability"
_SHARED_MODULES = ("juniper_observability", "juniper_observability.sentry")


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


@functools.cache
def _sources() -> tuple[tuple[Path, ast.Module], ...]:
    """Every module under ``src/`` but the tests, parsed."""
    return tuple((path, _parse(path)) for path in sorted(_SRC.rglob("*.py")) if "tests" not in path.relative_to(_SRC).parts)


def _sentry_init_calls(tree: ast.AST) -> list[ast.Call]:
    """Every ``sentry_sdk.init(...)`` call in ``tree``."""
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "init" and isinstance(node.func.value, ast.Name) and node.func.value.id == "sentry_sdk"]


def _wrapper_calls(tree: ast.AST) -> list[ast.Call]:
    """Every call to ``configure_sentry`` under a name ``from api.observability import configure_sentry [as name]`` bound."""
    names = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == _WRAPPER_MODULE for alias in node.names if alias.name == "configure_sentry"}
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names]


def _shared_references(tree: ast.AST) -> list[ast.AST]:
    """Every way ``tree`` reaches juniper-observability's ``configure_sentry``: a ``from`` import of it, or ``juniper_observability[.sentry].configure_sentry``."""
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module in _SHARED_MODULES and any(alias.name == "configure_sentry" for alias in node.names)]
    attributes = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "configure_sentry" and ast.unparse(node.value) in _SHARED_MODULES]
    return imports + attributes


def _bootstrap_problems(tree: ast.AST) -> list[str]:
    """Why ``tree`` is not a bootstrap that initializes Sentry through the wrapper alone (empty when it is)."""
    problems = [f"line {call.lineno}: sentry_sdk.init(...) is called directly" for call in _sentry_init_calls(tree)]
    problems += [f"line {node.lineno}: juniper-observability's configure_sentry is used directly" for node in _shared_references(tree)]
    if not _wrapper_calls(tree):
        problems.append("no call to configure_sentry imported from api.observability")
    return problems


def test_every_bootstrap_sentry_init_turns_local_variables_off() -> None:
    """The CLI's bootstrap initializes Sentry through the wrapper, whose shared function never captures frame locals."""
    problems = _bootstrap_problems(_parse(_MAIN_PY))
    assert not problems, f"src/main.py must initialize Sentry through api.observability.configure_sentry alone: {problems}"


def test_the_service_lifespan_calls_the_wrapper() -> None:
    tree = _parse(_APP_PY)
    assert _wrapper_calls(tree), "src/api/app.py no longer calls configure_sentry imported from api.observability"
    assert not _sentry_init_calls(tree) and not _shared_references(tree), "src/api/app.py must initialize Sentry through api.observability.configure_sentry alone"


def test_no_module_calls_sentry_sdk_init_directly() -> None:
    offenders = [f"{path.relative_to(_SRC)}:{call.lineno}" for path, tree in _sources() for call in _sentry_init_calls(tree)]
    assert not offenders, f"call api.observability.configure_sentry instead of sentry_sdk.init: {offenders}"


def test_only_the_wrapper_uses_the_shared_configure_sentry() -> None:
    assert _shared_references(_parse(_WRAPPER_PY)), "src/api/observability.py no longer calls juniper-observability's configure_sentry, so this guard would check nothing"
    offenders = [f"{path.relative_to(_SRC)}:{node.lineno}" for path, tree in _sources() if path != _WRAPPER_PY for node in _shared_references(tree)]
    assert not offenders, f"only src/api/observability.py may use juniper-observability's configure_sentry, so every init site gets cascor's options: {offenders}"


@pytest.mark.parametrize(
    "source",
    [
        "sentry_sdk.init(dsn='x')",
        "sentry_sdk.init(dsn='x', include_local_variables=True)",
        "sentry_sdk.init(dsn='x', include_local_variables=flag)",
    ],
)
def test_the_guard_rejects_an_init_that_leaves_locals_on(source: str) -> None:
    """Negative control: the matcher finds the call, and the bootstrap check fails on each wrong form."""
    tree = ast.parse(source)
    assert len(_sentry_init_calls(tree)) == 1
    assert _bootstrap_problems(tree)


@pytest.mark.parametrize(
    "source",
    [
        # 2.x's safe options, but straight to the SDK: on 3.x this raises, and it skips the profiling options.
        "sentry_sdk.init(dsn='x', include_local_variables=False)",
        # The wrapper, plus a second, direct init after it.
        "from api.observability import configure_sentry as c\nc('x', 's', 'v')\nsentry_sdk.init(dsn='x')",
        # The shared function, which skips cascor's options.
        "from juniper_observability import configure_sentry\nconfigure_sentry('x', 's', 'v')",
        "import juniper_observability.sentry\njuniper_observability.sentry.configure_sentry('x', 's', 'v')",
        # The wrapper imported but never called.
        "from api.observability import configure_sentry",
    ],
)
def test_the_guard_rejects_a_bootstrap_that_bypasses_the_wrapper(source: str) -> None:
    assert _bootstrap_problems(ast.parse(source))


@pytest.mark.parametrize(
    "source",
    [
        "from api.observability import configure_sentry\nconfigure_sentry(dsn, 'juniper-cascor', version)",
        "from api.observability import configure_sentry as _configure_sentry\n_configure_sentry(dsn, 'juniper-cascor', version)",
    ],
)
def test_the_guard_accepts_the_wrapper_alone(source: str) -> None:
    """Positive control: each check above can pass."""
    assert _bootstrap_problems(ast.parse(source)) == []
