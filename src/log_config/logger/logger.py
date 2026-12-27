#!/usr/bin/env python
####################################################################################################################################################################################################
# Project:       Juniper
# Application:   Dynamic Neural Network
# File Name:     logger.py
# Author:        Paul Calnon
#
# Date Created:  2024-04-02
# Last Modified: 2026-01-12
#
# License:       MIT License
# Copyright:     Copyright (c) 2024-2025 Paul Calnon
#
# Description:
#     This module provides a custom logger with custom log levels and a logging configuration.
#
#####################################################################################################################################################################################################
# Notes:
#     - This file contains a custom Logger class that extends the built-in logging.Logger class to add custom log levels.
#     - The Logger class allows for dynamic creation of custom log levels based on provided names, numbers, and methods.
#     - The Logger class also supports loading a logging configuration from a YAML file.
#
#
#     - Global flag to track if logging configuration has been applied
#     - global _LOGGER_SINGLETON_LOGGING_CONFIGURED
#     - _LOGGER_SINGLETON_LOGGING_CONFIGURED = _LOGGER_LOG_LOGGING_CONFIGURED_DEFAULT
#
#
#     - filename='<stdin>', lineno=4, function='__init__', code_context=None, index=None,
#     - frameinfo = getframeinfo(currentframe())
#     - print(f"Cascor: Logger: File: {frameinfo.filename}, Line: {frameinfo.lineno}")
#     - "[%(filename)s:%(lineno)d] (%(asctime)s) [%(levelname)s] %(message)s"
#
#
#####################################################################################################################################################################################################
# References:
#     References to setting custom log levels in Python's logging module
#     https://docs.python.org/3/library/logging.html#logging.addLevelName
#     https://docs.python.org/3/library/logging.html#logging.Logger.setLevel
#     https://stackoverflow.com/questions/2183233/how-to-add-a-custom-loglevel-to-pythons-logging-facility/35804945
#
#####################################################################################################################################################################################################
# TODO :
#
#####################################################################################################################################################################################################
# COMPLETED:
#
#
#####################################################################################################################################################################################################
import datetime

# import logging
import logging.config
import logging.handlers
import os
import pathlib
import sys
import traceback
import uuid

# `getouterframes` is deliberately NOT imported: see `_frame_info` below. Re-introducing it (or
# `inspect.stack`, which is `getouterframes(currentframe().f_back)`) puts an O(len(sys.modules))
# scan back on every log record. A regression guard asserts its absence.
from inspect import currentframe
from logging import addLevelName

import yaml
from juniper_logging import resolve, utc_timestamp
from juniper_logging.configure import FORMATS, MODES, default_mode
from juniper_logging.sinks import default_log_dir

from cascor_constants.constants import (
    _LOGGER_CONTENT_FIELD_NAMES_CONSOLE,
    _LOGGER_CONTENT_FIELD_NAMES_FILE,
    _LOGGER_CONTENT_FIELD_NAMES_LEVELNAME,
    _LOGGER_CONTENT_FIELD_NAMES_MESSAGE,
    _LOGGER_CONTENT_NAME,
    _LOGGER_DESTINATION_NAME_CONSOLE,
    _LOGGER_DESTINATION_NAME_FILE,
    _LOGGER_LOG_CONFIG_FILE_NAME,
    _LOGGER_LOG_CONFIG_FILE_PATH,
    _LOGGER_LOG_DATE_FORMAT,
    _LOGGER_LOG_DIR_CONSTANT,
    _LOGGER_LOG_FILE_NAME,
    _LOGGER_LOG_FILE_PATH,
    _LOGGER_LOG_FORMATTER_STRING,
    _LOGGER_LOG_FORMATTER_STRING_CONSOLE,
    _LOGGER_LOG_FORMATTER_STRING_CONSOLE_CONTENT,
    _LOGGER_LOG_FORMATTER_STRING_CONSOLE_PREFIX,
    _LOGGER_LOG_FORMATTER_STRING_FILE,
    _LOGGER_LOG_FORMATTER_STRING_FILE_CONTENT,
    _LOGGER_LOG_FORMATTER_STRING_FILE_PREFIX,
    _LOGGER_LOG_LEVEL_CUSTOM_NAMES_LIST,
    _LOGGER_LOG_LEVEL_LOGGING_CONFIG,
    _LOGGER_LOG_LEVEL_METHODS_DICT,
    _LOGGER_LOG_LEVEL_METHODS_LIST,
    _LOGGER_LOG_LEVEL_NAME,
    _LOGGER_LOG_LEVEL_NAME_CONSTANT,
    _LOGGER_LOG_LEVEL_NAMES_LIST,
    _LOGGER_LOG_LEVEL_NUMBERS_DICT,
    _LOGGER_LOG_LEVEL_NUMBERS_LIST,
    _LOGGER_LOG_LEVEL_REDEFINITION,
    _LOGGER_LOG_LOGGING_CONFIGURED_DEFAULT,
    _LOGGER_LOG_MESSAGE_DEFAULT,
    _LOGGER_NAME,
    _LOGGER_PREFIX_FIELD_NAME_ASCTIME,
    _LOGGER_PREFIX_FIELD_NAME_FILENAME,
    _LOGGER_PREFIX_FIELD_NAME_FUNCTION_NAME,
    _LOGGER_PREFIX_FIELD_NAME_LINE_NUMBER,
    _LOGGER_PREFIX_FIELD_NAMES_CONSOLE,
    _LOGGER_PREFIX_FIELD_NAMES_FILE,
    _LOGGER_PREFIX_FRAME_FILE_NAME,
    _LOGGER_PREFIX_FRAME_FUNC_NAME,
    _LOGGER_PREFIX_FRAME_LINE_NAME,
    _LOGGER_PREFIX_NAME,
)
from cascor_constants.constants_logging.constants_logging import _LOGGER_LOG_FILE_BACKUP_COUNT, _LOGGER_LOG_FILE_MAX_BYTES

# PLAN PR 2.7 (LR-31 layer 8): juniper-logging's project defaults, below cascor's own constants. The directory and the
# mode are juniper-logging's functions, read when resolved (default_log_dir, default_mode).
_PROJECT_LOG_CONSTANTS = {"level": "INFO", "file": "juniper_cascor.{pid}.log", "format": "text", "console": "true"}


########################################################################################################################################
# PLAN PR 2.1 (juniper-ml logging plan; LR-20, LR-23, LR-32): class attributes that read the resolved setting
########################################################################################################################################
class _LoggerClassSettings(type):
    """Keeps the class attributes callers already read and assign, over the class settings resolved when used.

    ``Logger._log_level`` reads the name of the level the class filters at now, and assigning a level name or number
    to it is the class setter, ``set_level``: the juniper-cambium adapter reads it, assigns WARNING and restores what it
    read (LR-23). Deleting it, which is what ``monkeypatch.setattr`` does on undo, clears the class setting, so the level
    resolves from the environment again. ``Logger._logging_file`` reads the file the class writes now and assigning a path sets
    the class directory and file name.

    Data descriptors on the metaclass win over the class's own ``__dict__``, so none of these names may also be
    assigned in the class body.
    """

    _log_level = property(lambda cls: cls.get_level(), lambda cls, value: cls.set_level(value), lambda cls: cls.set_level(None))
    _logging_file_path = property(lambda cls: str(cls.get_dir()), lambda cls, value: cls.set_dir(value), lambda cls: cls.set_dir(None))
    _logging_file_name = property(lambda cls: cls.get_file(), lambda cls, value: cls.set_file(value), lambda cls: cls.set_file(None))
    _logging_file = property(lambda cls: os.path.join(cls.get_dir(), _for_this_process(cls.get_file())), lambda cls, value: cls._set_logging_file(value), lambda cls: cls._set_logging_file(None))


########################################################################################################################################
# PLAN PR 2.3 (LR-43, LR-44): one file per process, written and rotated by one handler
########################################################################################################################################
def _for_this_process(file_name: str) -> str:
    """The file name with ``{pid}`` replaced by this process's PID, read now, so a forked child names its own file (ruling C5)."""
    return file_name.replace("{pid}", str(os.getpid()))


class _FileSink(logging.handlers.RotatingFileHandler):
    """The one handler that writes, and rotates, one process's log file (LR-44).

    Paths A, B and C each format their own record and hand this sink the finished line, so each path keeps its shape
    while one handler owns the file. The file opens at the first record: a directory that does not exist yet is created
    then, and one that cannot be written is said once per process on stderr while the records still reach the console
    (LR-42, ruling C7). Every record is flushed as it is written.
    """

    def __init__(self, path: str) -> None:
        super().__init__(path, maxBytes=_LOGGER_LOG_FILE_MAX_BYTES, backupCount=_LOGGER_LOG_FILE_BACKUP_COUNT, encoding="utf-8", delay=True)
        self.setFormatter(logging.Formatter("%(message)s"))

    def write_line(self, line: str, levelno: int = logging.NOTSET) -> None:
        self.handle(logging.makeLogRecord({"msg": line, "levelno": levelno, "levelname": logging.getLevelName(levelno)}))

    def _open(self):
        os.makedirs(os.path.dirname(self.baseFilename) or ".", exist_ok=True)
        return super()._open()

    def handleError(self, record) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, OSError):
            Logger._report_file_sink_failure(self.baseFilename, exc)
        else:
            super().handleError(record)


class UtcFormatter(logging.Formatter):
    """A stdlib formatter whose ``%(asctime)s`` is the ISO 8601 UTC stamp with milliseconds (PLAN PR 2.5; LR-50, LR-53).

    The logging YAML's formatters (Path B) and the service's text formatters (Path C) use it, so every writer stamps
    ``2026-09-01T10:35:59.045Z`` as Path A does; ``datefmt`` is ignored.
    """

    def formatTime(self, record, datefmt=None) -> str:
        return utc_timestamp(record)


class ProcessFileHandler(logging.Handler):
    """A stdlib handler that writes to the class Logger's file for this process (PLAN PR 2.3).

    The logging YAML (Path B) and the service's ``configure_logging`` (Path C) install this instead of their own file
    handlers. It formats the record with its own formatter and passes the line to the process's ``_FileSink``, so the
    file is the one Path A writes, resolved when the record is written (directory, name and PID), and only the sink
    rotates it. It opens nothing itself.
    """

    def emit(self, record) -> None:
        try:
            line = self.format(record)
        except Exception:
            self.handleError(record)
            return
        Logger._file_sink().write_line(line, record.levelno)


########################################################################################################################################
# Define the Logger class that extends the logging.Logger class (to add custom log levels)
########################################################################################################################################
class Logger(logging.getLoggerClass(), metaclass=_LoggerClassSettings):

    ####################################################################################################################################
    # Define Singleton to determine if Logging has already been Configured
    SingletonLoggingConfigured = _LOGGER_LOG_LOGGING_CONFIGURED_DEFAULT

    @classmethod
    def is_configured(cls):
        return cls.SingletonLoggingConfigured

    @classmethod
    def set_configured(cls):
        cls.SingletonLoggingConfigured = True

    ####################################################################################################################################
    # Logger Class Attributes
    _frm = currentframe
    # PLAN PR 2.5 (LR-50): a record's time is taken in UTC, so its stamp means the same on every host.
    _tsp = staticmethod(lambda: datetime.datetime.now(datetime.timezone.utc))

    _date_format = _LOGGER_LOG_DATE_FORMAT

    _console_name = _LOGGER_DESTINATION_NAME_CONSOLE
    _file_name = _LOGGER_DESTINATION_NAME_FILE

    # ``_logging_file_path``, ``_logging_file_name`` and ``_logging_file`` are resolved when read: see _LoggerClassSettings.
    # PID of the process that last said, on stderr, that it cannot write the log file
    # (LR-42 / ruling C7). Keyed by PID rather than a bool so a forked child says so once too.
    _file_sink_failure_pid = None

    _prefix_name = _LOGGER_PREFIX_NAME
    _content_name = _LOGGER_CONTENT_NAME

    _formatter_file_prefix = _LOGGER_LOG_FORMATTER_STRING_FILE_PREFIX
    _formatter_file_content = _LOGGER_LOG_FORMATTER_STRING_FILE_CONTENT
    _formatter_console_prefix = _LOGGER_LOG_FORMATTER_STRING_CONSOLE_PREFIX
    _formatter_console_content = _LOGGER_LOG_FORMATTER_STRING_CONSOLE_CONTENT

    _fieldnames_file_prefix = _LOGGER_PREFIX_FIELD_NAMES_FILE
    _fieldnames_file_content = _LOGGER_CONTENT_FIELD_NAMES_FILE
    _fieldnames_console_prefix = _LOGGER_PREFIX_FIELD_NAMES_CONSOLE
    _fieldnames_console_content = _LOGGER_CONTENT_FIELD_NAMES_CONSOLE

    _file_name = _LOGGER_PREFIX_FIELD_NAME_FILENAME
    _line_number = _LOGGER_PREFIX_FIELD_NAME_LINE_NUMBER
    _function_name = _LOGGER_PREFIX_FIELD_NAME_FUNCTION_NAME
    _asctime = _LOGGER_PREFIX_FIELD_NAME_ASCTIME
    _level_name = _LOGGER_CONTENT_FIELD_NAMES_LEVELNAME
    _message_name = _LOGGER_CONTENT_FIELD_NAMES_MESSAGE

    # RETIRED AS LEVEL STATE by P1.1 (cascor#573). These two are NO LONGER READ by the emit
    # path -- ``_log_level`` is the single configured level, written by ``set_level`` and read by
    # both ``isEnabledFor`` and ``_filter_by_level``. Do NOT wire either of them back into a
    # filtering decision: that is precisely the two-state split P1.1 removed.
    #
    # They are retained rather than deleted only because their sole remaining consumer is the
    # arc's instrument (juniper-ml util/ad-hoc/2026-09-02_logging_doc_refutation_probe.py), which
    # reads them to demonstrate the historical split. Their deletion belongs with P2.2, which also
    # removes ``_get_log_level`` / ``_get_log_level_check`` -- and is symbol loss, so it needs an
    # enumerated ``Allow-Symbol-Loss:`` trailer.
    #
    # They could never disagree with ``_log_level`` anyway: all three derive from
    # ``_LOG_CONFIG_LOG_LEVEL_NAME`` and move together with JUNIPER_CASCOR_LOG_LEVEL. Verified
    # across four environments by juniper-ml util/ad-hoc/2026-09-11_p11_level_constants_probe.py.
    # Since PLAN PR 2.1 ``_log_level`` is resolved when read (_LoggerClassSettings), while these two keep the value read
    # at import; they still decide nothing, so LR-32's rule that no import-time value outranks a setter holds.
    _level_logger_config = _LOGGER_LOG_LEVEL_LOGGING_CONFIG
    # _level_logger_name = "INFO"  # CASCOR-PERF-001: Was hardcoded, ignoring CASCOR_LOG_LEVEL env var
    _level_logger_name = _LOGGER_LOG_LEVEL_NAME  # CASCOR-PERF-001: Use configured value to respect CASCOR_LOG_LEVEL

    _field_names_file = [
        _file_name,
        _function_name,
        _line_number,
        _asctime,
        _level_name,
        _message_name,
    ]
    _field_names_console = [
        _file_name,
        _line_number,
        _asctime,
        _level_name,
        _message_name,
    ]

    _formatter_string_file = _LOGGER_LOG_FORMATTER_STRING_FILE
    _formatter_string_console = _LOGGER_LOG_FORMATTER_STRING_CONSOLE

    _frame_file = _LOGGER_PREFIX_FRAME_FILE_NAME
    _frame_line = _LOGGER_PREFIX_FRAME_LINE_NAME
    _frame_func = _LOGGER_PREFIX_FRAME_FUNC_NAME
    #: Rendered in place of a frame field that cannot be resolved -- a one-frame-deep stack, or a
    #: field name outside the three above. The predecessor raised IndexError in that case, from
    #: inside a logging call; a log line must never be the thing that fails a training run.
    _frame_unknown = "<unknown>"

    # ``_log_level`` is resolved when read: see _LoggerClassSettings.

    # PLAN PR 2.1 (LR-20, LR-31, LR-32): the class settings and their resolution. ``_class_settings`` holds what a class
    # setter set, layer 2 of LR-31; ``_resolved_settings`` memoises each parameter's resolution through layers 2 to 8.
    # A value is resolved the first time it is used, never at import, and again after any class setter or
    # ``refresh_settings()``, so a class setter always outranks the environment (cascor#814's failure, impossible by
    # construction). It is memoised because the guard and the filter run on every record: one ``os.environ`` lookup of
    # an unset name costs about 1 us (measured 2026-12-27), several per record would undo cascor#573. A process that
    # changes its own environment after logging calls ``refresh_settings()``.
    _class_settings: dict = {}
    _resolved_settings: dict = {}
    _settings_failure_reported: set = set()
    # PLAN PR 2.3 (LR-31): what the logging YAML says, LR-31's application-config layer, below every environment
    # variable. ``Logger.__init__`` fills it from the YAML's ``juniper`` logger when it loads the file.
    _config_settings: dict = {}
    # PLAN PR 2.7 (LR-31 layer 6): a project-wide logging config, as a mapping of parameter to value. cascor reads no
    # project config file of its own; a host that has one sets this mapping (empty: the layer is unset).
    _project_config_settings: dict = {}
    # PLAN PR 2.3 (LR-43, LR-44): this process's file sinks, one per file, and the PID they belong to. A forked child
    # inherits its parent's; the first record it writes finds the PID changed and starts its own.
    _file_sinks: dict = {}
    _file_sinks_pid = None

    # _level_trace = logging.getLevelName(1)
    _level_trace = "TRACE"
    # _level_verbose = logging.getLevelName(5)
    _level_verbose = "VERBOSE"
    _level_debug = logging.getLevelName(logging.DEBUG)
    _level_info = logging.getLevelName(logging.INFO)
    _level_status = "STATUS"
    _level_warning = logging.getLevelName(logging.WARNING)
    _level_error = logging.getLevelName(logging.ERROR)
    _level_critical = logging.getLevelName(logging.CRITICAL)
    # _level_fatal = logging.getLevelName(60)
    _level_fatal = "FATAL"

    # PERF (cascor#573, measured 2026-08-29): memoised level-name -> level-number map for the
    # per-record filter. ``_filter_by_level`` previously ran ``is_valid_level`` twice and
    # ``getLevelNumber`` twice per record -- roughly four ``_is_valid_level_name`` string
    # validations -- costing **11.19 s across 646,016 calls, 13.2% of candidate-worker self time**,
    # of which **91% were for records that were then discarded**. Levels are a closed set, so the
    # answer is cacheable.
    #
    # Caches negatives (None) as well as hits, so a repeatedly-invalid level is also cheap.
    #
    # MUST be invalidated whenever a level is registered: ``__init_custom_log_levels`` calls
    # ``addLevelName`` at RUNTIME (during ``Logger.__init__``), not only at import, so a level that
    # resolves to None early can legitimately become valid later. Caching without invalidation
    # would silently drop every record at a custom level. See ``_invalidate_level_cache``.
    _level_number_cache: dict = {}

    _level_names = {
        "TRACE": _level_trace,
        "VERBOSE": _level_verbose,
        "DEBUG": _level_debug,
        "INFO": _level_info,
        "STATUS": _level_status,
        "WARNING": _level_warning,
        "ERROR": _level_error,
        "CRITICAL": _level_critical,
        "FATAL": _level_fatal,
    }
    # P1.2 (cascor#573): DERIVED, not restated. This was a hardcoded literal table that happened
    # to agree with the canonical one -- the same shape P1.1 removed for the configured level, one
    # level up: the CLASS path (``_is_valid_level_number``, ``_get_level_number``,
    # ``_get_level_name``) read this dict while the INSTANCE path read
    # ``_LOGGER_LOG_LEVEL_NUMBERS_DICT``, two objects that merely happened to hold equal values.
    #
    # Verified equal before the swap, so no number changes here; what changes is that they can no
    # longer DRIFT (juniper-ml util/ad-hoc/2026-09-12_p12_level_table_equivalence.py).
    #
    # Canonical source: ``cascor_constants/constants.py`` ``_PROJECT_LOG_LEVEL_NUMBER_*``, reaching
    # this module through ``_PROJECT_… -> _LOG_CONFIG_… -> _LOGGER_LOG_LEVEL_NUMBERS_DICT``.
    # A copy, not an alias: mutating one must not silently retarget the other.
    _level_numbers = dict(_LOGGER_LOG_LEVEL_NUMBERS_DICT)
    # PLAN PR 2.1: number -> name, for the class level getters. Derived from the same table.
    _level_names_by_number = {number: name for name, number in _level_numbers.items()}

    # P1.2(d): symbolic level numbers, so call sites can say ``Logger.TRACE`` instead of a bare
    # ``1``. Deliberately distinct from the ``_level_trace = "TRACE"`` string attributes above --
    # those carry level NAMES, these carry level NUMBERS, and conflating them is how
    # ``isEnabledFor(level=5)  # TRACE`` (5 is VERBOSE) got written in candidate_unit.py.
    TRACE = _level_numbers["TRACE"]
    VERBOSE = _level_numbers["VERBOSE"]
    DEBUG = _level_numbers["DEBUG"]
    INFO = _level_numbers["INFO"]
    STATUS = _level_numbers["STATUS"]
    WARNING = _level_numbers["WARNING"]
    ERROR = _level_numbers["ERROR"]
    CRITICAL = _level_numbers["CRITICAL"]
    FATAL = _level_numbers["FATAL"]

    ####################################################################################################################################
    # Logger Class Methods
    @classmethod
    def _date(cls, format=None):
        # PLAN PR 2.5: ``%f`` is milliseconds (three digits), as in the ISO stamp, and an aware time is shown in UTC.
        return lambda d: (d.astimezone(datetime.timezone.utc) if d.tzinfo else d).strftime(format.replace("%f", f"{d.microsecond // 1000:03d}"))

    ####################################################################################################################################
    @classmethod
    def _frame_info(
        cls,
        frame=None,
    ):
        """Resolve the calling frame's file / line / function, without walking the stack.

        This was ``getattr(getouterframes(frame)[1], name)``, which is the single most expensive
        line in the trainer. Three costs compounded in it:

        1. ``getouterframes`` builds a ``FrameInfo`` for EVERY frame on the stack and this only
           ever wanted index ``[1]``. Each ``FrameInfo`` calls ``getframeinfo`` -> ``findsource``
           -> ``inspect.getmodule``.
        2. ``getmodule``'s cache-miss path runs ``for modname, module in sys.modules.copy()``
           -- it copies and scans the entire module table per call, O(len(sys.modules)). Worse,
           when the scan resolves nothing for a filename it never populates ``modulesbyfile`` for
           it, so every later call rescans.
        3. The returned closure re-walked the stack on EVERY field access.
           ``_console_dict`` reads 2 fields and ``_file_dict`` reads 3, so a single log record
           paid the full walk **five times**.

        Measured at a realistic stack depth (12) with 1,333 modules loaded: **20,711 us** per
        resolution, against **1.0 us** for the direct attribute reads below -- and native
        profiling of the candidate workers attributed ~78% of their CPU to these ``inspect``
        frames. It also scaled with ``len(sys.modules)``, which is what made the direct-CLI entry
        point (1,871 modules) ~1.33x slower per candidate epoch than the service (1,410).

        ``getouterframes(frame)[0]`` is ``frame`` itself and ``[1]`` is ``frame.f_back``, so the
        target is just the caller. Every field this logger asks for has an O(1) equivalent:
        ``FrameInfo.filename`` is ``getsourcefile(frame) or getfile(frame)``, and ``getfile`` on a
        frame IS ``f_code.co_filename`` -- identical for any real source file, and the callers
        ``os.path.basename`` it regardless. ``lineno`` and ``function`` map directly.

        Resolved ONCE here rather than per field, which removes the 5x multiplier as well.
        """
        target = frame.f_back if frame is not None else None
        if target is None:
            # Previously an IndexError out of ``getouterframes(...)[1]`` whenever the stack was
            # only one frame deep. A logging call must never raise, so degrade to a placeholder.
            return lambda name: cls._frame_unknown
        code = target.f_code
        fields = {
            cls._frame_file: code.co_filename,
            cls._frame_line: target.f_lineno,
            cls._frame_func: code.co_name,
        }
        return lambda name: fields.get(name, cls._frame_unknown)

    ####################################################################################################################################
    @classmethod
    def _console_dict(cls, frame=None, tsp=None, level=None, message=None):
        _get_frame_info = cls._frame_info(frame=frame)
        _time_info = cls._date(format=cls._date_format)
        return dict(
            zip(
                cls._field_names_console,
                [
                    os.path.basename(_get_frame_info(cls._frame_file)),
                    _get_frame_info(cls._frame_line),
                    _time_info(tsp),
                    level,
                    message,
                ],
                strict=False,
            )
        )

    @classmethod
    def _file_dict(cls, frame=None, tsp=None, level=None, message=None):
        _get_frame_info = cls._frame_info(frame=frame)
        _time_info = cls._date(format=cls._date_format)
        return dict(
            zip(
                cls._field_names_file,
                [
                    os.path.basename(_get_frame_info(cls._frame_file)),
                    _get_frame_info(cls._frame_func),
                    _get_frame_info(cls._frame_line),
                    _time_info(tsp),
                    level,
                    message,
                ],
                strict=False,
            )
        )

    ####################################################################################################################################
    # Define class methods to Test for valid log level name or number
    @classmethod
    def is_valid_level(cls, level=None) -> bool:
        # P1.1(c) (cascor#573): was ``_is_valid_level_number(level == level)``, which passed the
        # BOOLEAN ``level == level`` -- always True except for NaN -- instead of ``level``. Since
        # ``isinstance(True, int)`` and ``True == 1 == TRACE``, the predicate returned True for
        # every input: ``is_valid_level("BANANA")`` and ``is_valid_level(None)`` were both True.
        #
        # Behaviour-preserving at both existing call sites (``_resolve_level_number``, :488/:489),
        # which read ``getLevelNumber(level) if is_valid_level(level) else None``: ``getLevelNumber``
        # already returned None for an invalid level, so the pair yielded None either way. The fix
        # short-circuits instead, and makes the repo's only validity predicate able to say no --
        # a prerequisite for P4-G4 ("an unknown level name must fail loudly at configuration time"),
        # which is unimplementable while this returns True for everything.
        return cls._is_valid_level_name(level=level) or cls._is_valid_level_number(level=level)

    @classmethod
    def _is_valid_level_name(
        cls,
        level: str = None,
    ) -> bool:
        if isinstance(level, str):
            return level.upper() in cls._level_names.values()
        return False

    @classmethod
    def _is_valid_level_number(
        cls,
        level: int = None,
    ) -> bool:
        if isinstance(level, int):
            return level in cls._level_numbers.values()
        return False

    ####################################################################################################################################
    # Define class methods to get log level name or number
    @classmethod
    def _get_level_number(
        cls,
        level: str = None,
    ) -> int or None:
        if isinstance(level, str):
            valid_name = level.upper() if level.upper() in cls._level_names.values() else None
            return cls._level_numbers.get(valid_name) if valid_name is not None else None
        return None

    @classmethod
    def _get_level_name(
        cls,
        level: int = None,
    ) -> str or None:
        if isinstance(level, int):
            valid_level = level if level in cls._level_numbers.values() else None
            return cls._level_names.get(valid_level) if valid_level is not None else None
        return None

    ####################################################################################################################################
    # Define class methods to determine if Logger config level of Logger normal level should be used for log level filtering
    @classmethod
    def _get_log_level(
        cls,
        config_lvl=None,
        norm_lvl=None,
    ) -> int:
        return lambda c: norm_lvl if c else config_lvl

    @classmethod
    def _get_log_level_check(cls, config_lvl=None, norm_lvl=None):
        return cls._get_log_level(config_lvl=config_lvl, norm_lvl=norm_lvl)

    ####################################################################################################################################
    # Define class methods to convert log level from Number to and/or from Name.
    @classmethod
    def getLevelName(
        cls,
        level=None,
    ) -> str or None:
        if cls._is_valid_level_number(level=level):
            return cls._get_level_name(level=level)
        elif cls._is_valid_level_name(level=level):
            return level
        else:
            return None

    @classmethod
    def getLevelNumber(
        cls,
        level=None,
    ) -> int or None:
        if cls._is_valid_level_name(level=level):
            return cls._get_level_number(level=level)
        elif cls._is_valid_level_number(level=level):
            return level
        else:
            return None

    @classmethod
    def getLevelFrom(
        cls,
        level=None,
    ) -> str or int:
        return cls.getLevelNumber(level=level) or cls.getLevelName(level=level)

    ####################################################################################################################################
    # Define log level methods
    @classmethod
    def set_level(
        cls,
        level=None,
    ) -> None:
        """Set the class level (LR-31 layer 2), by name in any case or by number. **The single writer of the class level.**

        P1.1 (cascor#573) made one configured level, read by both the guard (``isEnabledFor``) and the emit filter
        (``_log_at_level``). PLAN PR 2.1 keeps it one value: ``_log_level``, ``_level_logger_name`` and
        ``_level_logger_config`` all read and write it (LR-23). ``None``, or a value that is not a cascor level, clears
        the class setting, so the level resolves from ``JUNIPER_CASCOR_LOG_LEVEL``, ``JUNIPER_LOG_LEVEL`` and the
        constant when next used, as an invalid level fell back to the default before. A number now sets that level; it
        used to fall back to the default too, because the name lookup was keyed by name.

        ``tests/unit/test_logger_level_state_reconciliation.py`` fails if the guard and the filter diverge.
        """
        cls._set_class_setting("level", cls._resolve_level_number(level) if level is not None else None)

    @classmethod
    def get_level(
        cls,
    ) -> str:
        """The name of the level the class filters at now: the class setting, else its resolution (LR-31 layers 3 to 8)."""
        return cls._level_names_by_number[cls._setting("level")]

    ####################################################################################################################################
    # PLAN PR 2.1 (LR-20, LR-31, LR-32): class setters and getters for every logging parameter, resolved when used.
    # The directory and file decide where ``_log_at_level`` writes now. The mode, format and console settings resolve
    # the same way; PLAN PR 2.3 makes the sinks act on them.
    @classmethod
    def set_dir(cls, directory=None) -> None:
        """Set the class log directory; ``None`` clears it, so ``JUNIPER_CASCOR_LOG_DIR``, ``JUNIPER_LOG_DIR`` or the context default decides."""
        cls._set_class_setting("dir", cls._parse_dir(directory) if directory is not None else None)

    @classmethod
    def get_dir(cls) -> pathlib.Path:
        """The directory the class writes its log file in now."""
        return cls._setting("dir")

    @classmethod
    def set_file(cls, file_name=None) -> None:
        """Set the class log file name, a bare name; ``None`` clears it, so ``JUNIPER_CASCOR_LOG_FILE``, ``JUNIPER_LOG_FILE`` or the constant decides."""
        cls._set_class_setting("file", cls._parse_file(file_name) if file_name is not None else None)

    @classmethod
    def get_file(cls) -> str:
        """The name of the file the class writes now."""
        return cls._setting("file")

    @classmethod
    def set_mode(cls, mode=None) -> None:
        """Set the class mode, ``custom`` or ``12factor``; ``None`` clears it."""
        cls._set_class_setting("mode", cls._parse_mode(mode) if mode is not None else None)

    @classmethod
    def get_mode(cls) -> str:
        """The mode the class is in now: ``custom``, or ``12factor`` (ruling C3's default under k8s, systemd or a container)."""
        return cls._setting("mode")

    @classmethod
    def set_format(cls, log_format=None) -> None:
        """Set the class record format, ``text`` or ``json``; ``None`` clears it."""
        cls._set_class_setting("format", cls._parse_format(log_format) if log_format is not None else None)

    @classmethod
    def get_format(cls) -> str:
        """The record format the class uses now."""
        return cls._setting("format")

    @classmethod
    def set_console(cls, console=None) -> None:
        """Turn the class console sink on or off (a bool, or a word such as ``on`` or ``false``); ``None`` clears it."""
        cls._set_class_setting("console", cls._parse_console(console) if console is not None else None)

    @classmethod
    def get_console(cls) -> bool:
        """Whether the class writes records to the console."""
        return cls._setting("console")

    @classmethod
    def bind(cls, name: str, level=None) -> "BoundLogger":
        """A logger for one object (PLAN PR 2.2; LR-21, ROADMAP decision 5's A2-bind, ruling C4).

        The object's settings are its own (LR-31 layer 1); each one it leaves unset is the class's, resolved when
        used. Setting the object's level never moves the class level or another object's. ``level=None`` inherits.
        """
        return BoundLogger(name, owner=cls, level=level)

    @classmethod
    def refresh_settings(cls) -> None:
        """Re-read the environment at the next use. Class settings stay; only their resolution is redone."""
        cls._resolved_settings.clear()
        cls._sync_stdlib_level()

    @classmethod
    def _sync_stdlib_level(cls) -> None:
        # PLAN PR 2.3 (LR-35): once the YAML has configured the ``juniper`` stdlib logger (Path B), it filters at the
        # class level, so the class path and the stdlib path follow one resolution. Before that it has only a
        # NullHandler and no level of its own.
        if cls.is_configured():
            # Resolved without memoising: a setter clears the memo, and the next record refills it.
            logging.getLogger(_LOGGER_NAME).setLevel(cls._class_settings.get("level") or cls._resolve_setting("level"))

    @classmethod
    def _file_sink(cls, path=None) -> "_FileSink":
        """This process's sink for ``path`` (default: the class file now), made at first use; one per file (LR-44)."""
        path = os.path.abspath(cls._logging_file if path is None else path)
        if cls._file_sinks_pid != os.getpid():
            # A forked child: the inherited sinks write the parent's files. Drop them without closing; closing would
            # close a descriptor the parent still owns only in the child, and each record was flushed when written.
            cls._file_sinks = {}
            cls._file_sinks_pid = os.getpid()
        sink = cls._file_sinks.get(path)
        if sink is None:
            sink = cls._file_sinks.setdefault(path, _FileSink(path))
        return sink

    @classmethod
    def _set_logging_file(cls, path=None) -> None:
        # ``Logger._logging_file = path`` sets the class directory and file name together; deleting it clears both.
        if path is None:
            cls.set_dir(None)
            cls.set_file(None)
        else:
            cls.set_dir(os.path.dirname(os.fspath(path)) or ".")
            cls.set_file(os.path.basename(os.fspath(path)))

    @classmethod
    def _set_class_setting(cls, param, value) -> None:
        if value is None:
            cls._class_settings.pop(param, None)
        else:
            cls._class_settings[param] = value
        cls._resolved_settings.clear()
        if param == "level":
            cls._sync_stdlib_level()

    @classmethod
    def _setting(cls, param):
        """The parameter's value now: memoised until a class setter or ``refresh_settings()`` (see ``_resolved_settings``)."""
        try:
            return cls._resolved_settings[param]
        except KeyError:
            value = cls._resolved_settings[param] = cls._resolve_setting(param)
            return value

    @classmethod
    def _resolve_setting(cls, param):
        # LR-31's eight layers through juniper-logging's resolver, so cascor reads the same variable names, in the same
        # order, as every other Juniper logger. The logging YAML's level is the application-config layer (PLAN PR 2.3);
        # the project config and constants are layers 6 and 8 (PLAN PR 2.7).
        parse, app_constant, legacy_env, project_constant = cls._setting_specs()[param]
        constant = app_constant if app_constant is not None else project_constant
        try:
            return resolve(param, app="cascor", class_value=cls._class_settings.get(param), app_config=cls._config_settings, project_config=cls._project_config_settings, app_constant=app_constant, project_constant=project_constant, legacy_env=legacy_env, parse=parse).value
        except ValueError as exc:
            # A bad value in the environment must not raise out of a logging call, nor be ignored silently (LR-15): say
            # where it is, once per parameter and process, and use the constant.
            if (os.getpid(), param) not in cls._settings_failure_reported:
                cls._settings_failure_reported.add((os.getpid(), param))
                print(f"juniper-cascor: ignoring the log {param} setting: {exc}; using {constant!r}", file=sys.stderr)
            return parse(constant)

    @classmethod
    def _setting_specs(cls):
        # param -> (parse, application constant, legacy variable names, project constant). cascor's constants are the
        # application layer (7); cascor has none for mode, format and console, so juniper-logging's project defaults
        # (layer 8) decide those unless a higher layer is set.
        return {
            "level": (cls._parse_level, _LOGGER_LOG_LEVEL_NAME_CONSTANT, ("CASCOR_LOG_LEVEL",), _PROJECT_LOG_CONSTANTS["level"]),
            "dir": (cls._parse_dir, _LOGGER_LOG_DIR_CONSTANT, (), default_log_dir("juniper-cascor")),
            "file": (cls._parse_file, _LOGGER_LOG_FILE_NAME, (), _PROJECT_LOG_CONSTANTS["file"]),
            "mode": (cls._parse_mode, None, (), default_mode()),
            "format": (cls._parse_format, None, (), _PROJECT_LOG_CONSTANTS["format"]),
            "console": (cls._parse_console, None, (), _PROJECT_LOG_CONSTANTS["console"]),
        }

    @classmethod
    def _parse_level(cls, value) -> int:
        number = cls._resolve_level_number(value.strip() if isinstance(value, str) else value)
        if number is None:
            raise ValueError(f"unknown log level {value!r}; use one of {', '.join(cls._level_numbers)}")
        return number

    @staticmethod
    def _parse_dir(value) -> pathlib.Path:
        text = os.fspath(value).strip() if isinstance(value, (str, os.PathLike)) else None
        if not text:
            raise ValueError(f"{value!r} is not a directory")
        return pathlib.Path(text).expanduser()

    @staticmethod
    def _parse_file(value) -> str:
        text = str(value).strip()
        if not text or os.sep in text or "/" in text:
            raise ValueError(f"{value!r} is not a bare file name")
        return text

    @staticmethod
    def _parse_mode(value) -> str:
        text = str(value).strip().lower()
        if text not in MODES:
            raise ValueError(f"{value!r} is not one of {', '.join(MODES)}")
        return text

    @staticmethod
    def _parse_format(value) -> str:
        text = str(value).strip().lower()
        if text not in FORMATS:
            raise ValueError(f"{value!r} is not one of {', '.join(FORMATS)}")
        return text

    @staticmethod
    def _parse_console(value) -> bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{value!r} is not a boolean (true, false, on, off, yes, no, 1, 0)")

    ####################################################################################################################################
    @classmethod
    def _logging_message(
        cls,
        formatter_string=None,
        dict_method=None,
        a=None,
        b=None,
    ) -> str:
        return lambda frame, tsp, level, message: formatter_string % dict_method(frame=frame, tsp=tsp, level=level, message=message)

    ####################################################################################################################################
    @classmethod
    def _invalidate_level_cache(cls) -> None:
        """Drop the memoised level->number map. Call after ANY level registration.

        ``addLevelName`` is invoked at runtime by ``__init_custom_log_levels``, so a name that
        resolved to None before registration becomes valid after it. Without this, the negative
        cache entry would persist and every record at that custom level would be silently
        discarded -- a failure that produces no error and no output.
        """
        cls._level_number_cache.clear()

    @classmethod
    def _resolve_level_number(cls, level):
        """Memoised ``getLevelNumber`` with the validity check folded in.

        Returns the level number, or ``None`` when the level is invalid -- identical semantics to
        the ``is_valid_level`` + ``getLevelNumber`` pair it replaces, including the None result
        that makes ``_filter_by_level`` return False.
        """
        try:
            return cls._level_number_cache[level]
        except KeyError:
            pass
        except TypeError:
            # Unhashable level (a list, say). Cannot be cached; resolve it the slow way rather
            # than raising out of a logging call.
            return cls.getLevelNumber(level) if cls.is_valid_level(level=level) else None
        num = cls.getLevelNumber(level) if cls.is_valid_level(level=level) else None
        cls._level_number_cache[level] = num
        return num

    @classmethod
    def _filter_by_level(cls, level=None, log_level=None) -> bool:
        # CASCOR-PERF-003: Fixed bug where is_valid_level() result (boolean) was passed
        # to getLevelNumber() instead of the actual level name/number.
        # Validate first, then get the number from the original level value.
        #
        # PERF (cascor#573): the validate-then-resolve pair is memoised in _resolve_level_number.
        # Semantics are unchanged -- an invalid level still yields None and therefore False -- but
        # the steady state is two dict lookups instead of four string validations.
        valid_level_num = cls._resolve_level_number(level)
        valid_loglevel_num = cls._resolve_level_number(log_level)
        if valid_level_num is None or valid_loglevel_num is None:
            return False
        # Message should only be logged if message_level >= configured_log_level
        # e.g., DEBUG(10) should NOT be logged when log_level is WARNING(30)
        return valid_level_num >= valid_loglevel_num

    ####################################################################################################################################
    # Define Logger class log level Logging with Filtering methods
    @classmethod
    def _log_at_level(cls, frame=None, tsp=None, level=None, message=None, args=None, source=None) -> None:
        # P1.1(b) (cascor#573): the emit filter reads ``_log_level`` -- the SAME value
        # ``set_level`` writes and ``isEnabledFor`` reads. It previously resolved its threshold
        # from ``_level_logger_config`` / ``_level_logger_name``, neither of which ``set_level``
        # ever wrote and the latter of which was assigned once in the class body and never again.
        # ``Logger.set_level(...)`` -- called on construction by candidate_unit.py:188 and :297 --
        # was therefore a NO-OP for emission: it opened every guard while the records behind them
        # were still discarded. A correct guard and a broken guard produced the same log, which is
        # why this is verified by probe (tests/unit/test_logger_level_state_reconciliation.py)
        # rather than by log inspection.
        # PLAN PR 2.1: the threshold is the class level resolved when used (``_setting``), the same value
        # ``set_level`` writes and ``isEnabledFor`` reads. PLAN PR 2.2: ``source`` is a BoundLogger emitting
        # through this path; its own level and file, each falling back to the class's, decide instead.
        level_number = cls._resolve_level_number(level)
        threshold = cls._setting("level") if source is None else source._threshold()
        if level_number is not None and level_number >= threshold:
            # Lazy formatting: only interpolate %s args when the message passes the level filter
            if args:
                message = message % args
            _console_message = cls._logging_message(cls._formatter_string_console, cls._console_dict)
            print(f"+{_console_message(frame, tsp, level, message)}")
            # PLAN PR 2.3: 12-factor mode writes stdout only and opens no file (LR-02, ruling C8). In custom mode the line
            # goes to this process's file through its one sink (LR-43, LR-44), which creates a missing directory (a fresh
            # checkout has no ``logs/``; ``JUNIPER_CASCOR_LOG_DIR`` may name a new one) and, when the file cannot be
            # written, says so once on stderr instead of raising into training (LR-42, ruling C7).
            if (cls._setting("mode") if source is None else source.get_mode()) == "12factor":
                return
            _file_message = cls._logging_message(cls._formatter_string_file, cls._file_dict)
            cls._file_sink(cls._logging_file if source is None else source._logging_file).write_line(f"+{_file_message(frame, tsp, level, message)}", level_number)

    @classmethod
    def _report_file_sink_failure(cls, path, exc) -> None:
        if cls._file_sink_failure_pid == os.getpid():
            return
        cls._file_sink_failure_pid = os.getpid()
        print(f"juniper-cascor: cannot write log file {path} ({type(exc).__name__}: {exc}); logging to the console only", file=sys.stderr)

    @classmethod
    def _apply_class_settings_to_yaml(cls, configs: dict) -> None:
        """Make the logging YAML (Path B) follow the class settings before ``dictConfig`` applies it (PLAN PR 2.3).

        * Its ``juniper`` level becomes LR-31's application-config layer, below ``JUNIPER_CASCOR_LOG_LEVEL`` and every
          other environment variable (it used to win over them), and the ``juniper`` logger filters at the resolved
          class level (``_sync_stdlib_level``).
        * Its handlers stop filtering: the logger level decides which records pass, so a VERBOSE record reaches the file
          at ``JUNIPER_CASCOR_LOG_LEVEL=TRACE`` and both modes deliver the same records (LR-07).
        * Its file handlers write this process's file through ``ProcessFileHandler``, so the class path and this path
          share one file and one rotation owner (LR-43, LR-44); in 12-factor mode they are removed and nothing opens a
          file (LR-02). Nothing opens a file here, so an unwritable directory cannot stop a network being built (LR-42).
        """
        juniper = configs.get("loggers", {}).get(_LOGGER_NAME)
        level = juniper.get("level") if isinstance(juniper, dict) else None
        cls._config_settings = {} if level is None else {"level": level}
        cls._resolved_settings.clear()
        if isinstance(juniper, dict):
            juniper["level"] = cls._setting("level")
        handlers = configs.get("handlers", {})
        file_handler_names = set()
        for handler_name, handler_cfg in handlers.items():
            if not isinstance(handler_cfg, dict):
                continue
            handler_cfg.pop("level", None)
            if handler_cfg.get("class") in ("logging.FileHandler", "logging.handlers.RotatingFileHandler"):
                file_handler_names.add(handler_name)
                handlers[handler_name] = {"()": f"{__name__}.ProcessFileHandler", **({"formatter": handler_cfg["formatter"]} if "formatter" in handler_cfg else {})}
        if cls._setting("mode") == "12factor":
            for handler_name in file_handler_names:
                del handlers[handler_name]
            for section in [*configs.get("loggers", {}).values(), configs.get("root")]:
                if isinstance(section, dict) and "handlers" in section:
                    section["handlers"] = [h for h in section["handlers"] if h not in file_handler_names]

    ####################################################################################################################################
    # Define logging methods
    @classmethod
    def trace(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_trace, message=message, args=args or None)

    @classmethod
    def verbose(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_verbose, message=message, args=args or None)

    @classmethod
    def debug(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_debug, message=message, args=args or None)

    @classmethod
    def info(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_info, message=message, args=args or None)

    @classmethod
    def status(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_status, message=message, args=args or None)

    @classmethod
    def warning(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_warning, message=message, args=args or None)

    @classmethod
    def error(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_error, message=message, args=args or None)

    @classmethod
    def critical(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_critical, message=message, args=args or None)

    @classmethod
    def fatal(
        cls,
        message=None,
        *args,
    ) -> None:
        cls._log_at_level(frame=cls._frm(), tsp=cls._tsp(), level=cls._level_fatal, message=message, args=args or None)

    ####################################################################################################################################
    # Define the init method for the Logger class
    # TODO: Need to clean-up this steaming pile
    def __init__(
        self,
        _Logger__log_config: logging.config = None,
        _Logger__log_config_file_path: str = _LOGGER_LOG_CONFIG_FILE_PATH,
        _Logger__log_config_file_name: str = _LOGGER_LOG_CONFIG_FILE_NAME,
        _Logger__log_date_format: str = _LOGGER_LOG_DATE_FORMAT,
        _Logger__log_file_name: str = _LOGGER_LOG_FILE_NAME,
        _Logger__log_file_path: str = _LOGGER_LOG_FILE_PATH,
        _Logger__log_formatter_string: str = _LOGGER_LOG_FORMATTER_STRING,
        # _Logger__log_level: int = _LOGGER_LOG_LEVEL,
        _Logger__log_level_custom_names_list: list = _LOGGER_LOG_LEVEL_CUSTOM_NAMES_LIST,
        _Logger__log_level_logging_config: int = _LOGGER_LOG_LEVEL_LOGGING_CONFIG,
        _Logger__log_level_methods_dict: dict = _LOGGER_LOG_LEVEL_METHODS_DICT,
        _Logger__log_level_methods_list: list = _LOGGER_LOG_LEVEL_METHODS_LIST,
        _Logger__log_level_name: str = _LOGGER_LOG_LEVEL_NAME,
        _Logger__log_level_names_list: list = _LOGGER_LOG_LEVEL_NAMES_LIST,
        _Logger__log_level_numbers_dict: dict = _LOGGER_LOG_LEVEL_NUMBERS_DICT,
        _Logger__log_level_numbers_list: list = _LOGGER_LOG_LEVEL_NUMBERS_LIST,
        _Logger__log_level_redefinition: bool = _LOGGER_LOG_LEVEL_REDEFINITION,
        _Logger__log_message_default: str = _LOGGER_LOG_MESSAGE_DEFAULT,
        _Logger__uuid: str = None,
        **kwargs,
    ):

        Logger.debug("Logger: __init__: Starting Logger initialization with parameters:")
        for key, value in kwargs.items():
            Logger.debug(f"Logger: __init__:   {key}: {value}")

        # Initialize Logger class file name and path attributes
        Logger.debug("Logger: __init__: Initializing Logger class file name and path attributes")
        self.log_file_name = _Logger__log_file_name or __name__
        self.log_file_path = _Logger__log_file_path or str(_LOGGER_LOG_FILE_PATH)

        # Initialize Logger class config file name and path attributes
        Logger.debug("Logger: __init__: Initializing Logger class config file name and path attributes")
        self.log_config_file_name = str(_Logger__log_config_file_name or _LOGGER_LOG_CONFIG_FILE_NAME)
        self.log_config_file_path = _Logger__log_config_file_path or str(_LOGGER_LOG_CONFIG_FILE_PATH)
        self.log_config_file = str(os.path.join(self.log_config_file_path, self.log_config_file_name))

        # Initialize Logger class attributes for log formatting and config
        Logger.debug("Logger: __init__: Initializing Logger class attributes for log formatting and config")
        self.log_formatter_string = _Logger__log_formatter_string or _LOGGER_LOG_FORMATTER_STRING
        self.log_message_default = _Logger__log_message_default or _LOGGER_LOG_MESSAGE_DEFAULT
        self.log_level_redefinition = _Logger__log_level_redefinition or _LOGGER_LOG_LEVEL_REDEFINITION

        # Initialize Logger class attributes for logging configuration
        Logger.debug("Logger: __init__: Initializing Logger class attributes for logging configuration")
        self.log_level_custom_names_list = _Logger__log_level_custom_names_list or _LOGGER_LOG_LEVEL_CUSTOM_NAMES_LIST
        self.log_level_methods_dict = _Logger__log_level_methods_dict or _LOGGER_LOG_LEVEL_METHODS_DICT
        self.log_level_methods_list = _Logger__log_level_methods_list or _LOGGER_LOG_LEVEL_METHODS_LIST
        self.log_level_name = _Logger__log_level_name or _LOGGER_LOG_LEVEL_NAME
        self.log_level_logging_config = _Logger__log_level_logging_config or _LOGGER_LOG_LEVEL_LOGGING_CONFIG
        self.log_level_names_list = _Logger__log_level_names_list or _LOGGER_LOG_LEVEL_NAMES_LIST
        self.log_level_numbers_dict = _Logger__log_level_numbers_dict or _LOGGER_LOG_LEVEL_NUMBERS_DICT
        self.log_level_numbers_list = _Logger__log_level_numbers_list or _LOGGER_LOG_LEVEL_NUMBERS_LIST

        # Initialize Logger class attributes for log date formatting
        Logger.debug("Logger: __init__: Initializing Logger class attributes for log date formatting")
        self.log_date_format = _Logger__log_date_format or _LOGGER_LOG_DATE_FORMAT

        # Call the superclass __init__ method for Logging class using the named logger instead of root logger
        Logger.debug(f"Logger: __init__: Calling superclass __init__ method for Logger class with name: {self.log_file_name}, level: {self.log_level_logging_config}")
        super().__init__(name=self.log_file_name, level=self.log_level_logging_config)  # Use project logger name
        # super().__init__(name=_LOGGER_NAME, level=self.log_level_logging_config)  # Use project logger name

        Logger.debug(f"Logger: __init__: Logging Config: logging.config: Type: {type(logging.config)} Value: {logging.config}")
        Logger.debug(f"Logger: __init__: Logging Config: _Logger__log_config: Type: {type(_Logger__log_config)} Value: {_Logger__log_config}")
        # add the logging.config to the Logger class for config file loading and initialization
        Logger.debug("Logger: __init__: add the logging.config to the Logger class for config file loading and initialization")
        if _Logger__log_config and hasattr(_Logger__log_config, "dictConfig"):
            self.config = _Logger__log_config
        else:
            # Use logging.config when _Logger__log_config is None or not a valid logging config object
            Logger.debug("Logger: __init__: Use logging.config when _Logger__log_config is None or not a valid logging config object")
            self.config = logging.config
            if _Logger__log_config is None:
                Logger.warning("Logger: __init__: Warning: _Logger__log_config doesn't have dictConfig method, using logging.config instead")

        Logger.debug(f"Logger: __init__: Added Logging.config to the Logger class instance: Type: {type(self.config)} Value set to: {self.config}")
        Logger.debug(f"Logger: __init__: Config has dictConfig method: {hasattr(self.config, 'dictConfig')}")

        # Configure the logger with all custom log levels FIRST. This must happen before loading the YAML configuration
        Logger.debug("Logger: __init__: Configure the logger with all custom log levels FIRST. This must happen before loading the YAML configuration")
        Logger.debug(f"Logger: __init__: Configuring custom log levels for Logger class with names: {self.log_level_names_list}, numbers: {self.log_level_numbers_dict}, methods: {self.log_level_methods_dict}")
        self._init_custom_log_levels(
            custom_names_list=self.log_level_custom_names_list,
            numbers_dict=self.log_level_numbers_dict,
            methods_dict=self.log_level_methods_dict,
            allow_redefinition=self.log_level_redefinition,
        )

        # TODO: This might be a good place to check if custom log levels are being successfully assigned
        # Update the Logger instance simple logging config with the provided log config values
        Logger.debug(f"Logger: __init__: Updating Logger instance config with handler values: {self.handlers}")
        if not self.handlers:
            handler = logging.StreamHandler()
            formatter = UtcFormatter(fmt=self.log_formatter_string)
            handler.setFormatter(formatter)
            self.addHandler(handler)
        Logger.debug(f"Logger: __init__: Completed Updating Logger instance config with handler values: {self.handlers}")

        # Only configure logging once globally to avoid conflicts:   if not self.__class__._LOGGER_SINGLETON_LOGGING_CONFIGURED
        # IMPORTANT: Custom log levels must be defined before configuring Logging using the log config yaml file.
        Logger.debug("Logger: __init__: Only configure logging once globally to avoid conflicts:   if not self.__class__._LOGGER_SINGLETON_LOGGING_CONFIGURED")
        Logger.debug("Logger: __init__: IMPORTANT: Custom log levels must be defined before configuring Logging using the log config yaml file.")
        if not Logger.is_configured():
            Logger.debug(f"Logger: __init__: Configuring logging using the config dict read from logging config file: {self.log_config_file}")
            self.logger_configs = None
            try:
                with open(self.log_config_file, "r") as self.log_conf:
                    self.logger_configs = yaml.safe_load(self.log_conf.read())  # Read logging config yaml and create Config Dict
                    Logger.debug(f"Logger: __init__: self.logger_configs: Type: {type(self.logger_configs)}, Has dictConfig: {hasattr(self.logger_configs, 'dictConfig')}")
                Logger.debug(f"Logger: __init__: self.logger_configs: Type: {type(self.logger_configs)}, Has dictConfig: {hasattr(self.logger_configs, 'dictConfig')}")
            except Exception as e:
                Logger.error(f"Logger: __init__: Error reading config file for Juniper project logging: {e}")
                traceback.print_exc()

            # Logger.info(f"Logger: __init__: Loaded logging config from {self.log_config_file_path}")
            Logger.debug(f"Logger: __init__: Loaded logging config from {self.log_config_file_path}")
            # Logger.info(f"Logger: __init__: self.config: Type: {type(self.config)}, Has dictConfig: {hasattr(self.config, 'dictConfig')}")
            Logger.debug(f"Logger: __init__: self.config: Type: {type(self.config)}, Has dictConfig: {hasattr(self.config, 'dictConfig')}")

            Logger.debug(f"Logger: __init__: Configure as Singleton: Class Variable: logging configured flag: {self.__class__.SingletonLoggingConfigured}")
            Logger.debug("Logger: __init__: Configuring logging using the config dict read from logging config file")
            Logger.debug(f"Logger: __init__: Loaded logging config from {self.log_config_file_path}")
            Logger.debug(f"Logger: __init__: self.config: Type: {type(self.config)}, Has dictConfig: {hasattr(self.config, 'dictConfig')}")

            # Only configure if we have a valid config dictionary and a valid config object
            if self.logger_configs and isinstance(self.logger_configs, dict) and hasattr(self.config, "dictConfig"):
                self._apply_class_settings_to_yaml(self.logger_configs)
                # Fix C4 (training-runtime defects plan 2026-07-11, §5 T5): logging.config.dictConfig defaults
                # disable_existing_loggers to True when the key is absent from the config dict, which disabled every
                # logger created before the engine's first logging init — uvicorn.access / uvicorn.error / uvicorn and
                # juniper_cascor.api — the moment start_training constructed the first network inside the uvicorn
                # process (access log permanently silent, incident 2026-07-10 18:19:56). Default it to False here so
                # every loaded YAML is safe by default; a config may still opt in explicitly.
                self.logger_configs.setdefault("disable_existing_loggers", False)
                # Fix C4 (root-clobber guard): when a host application already owns the root logger (uvicorn plus
                # api.observability.configure_logging attach root handlers at API-server startup), applying the YAML's
                # `root:` section would strip those handlers and impose the YAML root level on the whole process. The
                # engine's own logging is fully carried by the named `juniper` logger (dedicated handlers,
                # propagate: False), so scope the engine config to its named loggers and leave the host's root alone.
                # Standalone runs (main.py / spiral_problem) reach this first init with a bare root logger — the
                # Logger classmethod path is print-based and attaches no root handlers — and still get the YAML root.
                if logging.getLogger().handlers:
                    Logger.debug("Logger: __init__: Root logger already has handlers (host application owns root) — skipping the YAML root section")
                    self.logger_configs.pop("root", None)
                Logger.debug(f"Logger: __init__: Applying dictConfig with loaded configuration: {self.logger_configs}")
                self.config.dictConfig(self.logger_configs)  # Load the config Dict into Logging Object
                # Logger.info(f"Logger: __init__: Successfully applied dictConfig: {self.config}")
                Logger.debug(f"Logger: __init__: Successfully applied dictConfig: {self.config}")
                Logger.set_configured()
                Logger._sync_stdlib_level()
                # Logger.info("Logger: __init__: Successfully applied dictConfig")
                Logger.debug("Logger: __init__: Successfully applied dictConfig")
            else:
                Logger.warning("Logger: __init__: Falling back to basic logging configuration")
                Logger.warning(f"Logger: __init__: Skipping dictConfig - configs invalid: {bool(self.logger_configs)}, is dict: {isinstance(self.logger_configs, dict)}, has dictConfig: {hasattr(self.config, 'dictConfig')}")
        else:
            Logger.warning("Logger: __init__: Logging already configured globally, skipping YAML configuration")

        # Set the logger to the current instance
        # Logger.info("Logger: __init__: Setting Logger instance to self")
        Logger.debug("Logger: __init__: Setting Logger instance to self")
        self.set_logger(self)
        Logger.debug(f"Logger: __init__: Logger instance set to self: Type: {type(self.logger)}, Value: {self.logger}")
        # self.debug(f"Logger: __init__: Logger instance set to self: Type: {type(self.logger)}, Value: {self.logger}")

        # Set log level to the provided log level
        # Logger.info(f"Logger: __init__: Setting Temporary log level for configuring Logger instance: {_Logger__log_level_logging_config}")
        Logger.debug(f"Logger: __init__: Setting Temporary log level for configuring Logger instance: {_Logger__log_level_logging_config}")
        # self.info(f"Logger: __init__: Setting Temporary log level for configuring Logger instance: {_Logger__log_level_logging_config}")
        self.set_log_level(_Logger__log_level_logging_config)  # Set the log level for the Logger instance

        # Logger.info(f"Logger: __init__: Logger instance log level set to: {self.get_log_level()}, log level name: {self.get_log_level_name()}")
        # self.info(f"Logger: __init__: Logger instance log level set to: {self.get_log_level()}, log level name: {self.get_log_level_name()}")
        self.debug(f"Logger: __init__: Logger instance log level set to: {self.get_log_level()}, log level name: {self.get_log_level_name()}")

        # Logger.debug(f"Logger: __init__: Logger class custom log levels configured with names: {self.log_level_names_list}, numbers: {self.log_level_numbers_dict}, methods: {self.log_level_methods_dict}")
        self.debug(f"Logger: __init__: Logger class custom log levels configured with names: {self.log_level_names_list}, numbers: {self.log_level_numbers_dict}, methods: {self.log_level_methods_dict}")
        # Logger.debug(f"Logger: __init__: Logger class custom log levels configured with updated level set: Value: {self.getEffectiveLevel()}, Name: {logging.getLevelName(self.getEffectiveLevel())}")
        self.debug(f"Logger: __init__: Logger class custom log levels configured with updated level set: Value: {self.getEffectiveLevel()}, Name: {logging.getLevelName(self.getEffectiveLevel())}")
        # Logger.debug("Logger: __init__: Completed configuration of custom log levels for Logger class.")
        self.debug("Logger: __init__: Completed configuration of custom log levels for Logger class.")

        # Logger.info("Logger: __init__: Completed initialization of Logging for Logger class.")
        # self.info("Logger: __init__: Completed initialization of Logging for Logger class.")
        self.debug("Logger: __init__: Completed initialization of Logging for Logger class.")

        # self.trace("Logger: __init__: Completed configuration of Logger class.")
        # self.verbose("Logger: __init__: Completed configuration of Logger class.")
        # self.debug("Logger: __init__: Completed configuration of Logger class.")
        # self.info("Logger: __init__: Completed configuration of Logger class.")
        # self.warning("Logger: __init__: Completed configuration of Logger class.")
        # self.error("Logger: __init__: Completed configuration of Logger class.")
        # self.critical("Logger: __init__: Completed configuration of Logger class.")
        # self.fatal("Logger: __init__: Completed configuration of Logger class.")

    ####################################################################################################################################
    # Define private methods for the Logger class
    ####################################################################################################################################

    ####################################################################################################################################
    # Define an init method to configure custom log levels
    def _init_custom_log_levels(
        self,
        custom_names_list: list[str] = None,
        numbers_dict: dict[str, int] = None,
        methods_dict: dict[str, str] = None,
        allow_redefinition: bool = False,
        **kwargs,
    ) -> None:
        """
        Description:
            Initialize custom log levels for the Logger class.
        Args:
            custom_names_list: List of custom log level names.
            numbers_dict: Dictionary mapping custom log level names to their corresponding numbers.
            methods_dict: Dictionary mapping custom log level names to their corresponding methods.
            allow_redefinition: Boolean indicating whether to allow redefinition of custom log levels.
        Returns:
            None
        Notes:
            This method configures the Logger class with custom log levels based on the provided lists and dictionaries.
            It dynamically creates log methods for each custom log level and assigns them to the Logger class.
        """
        # Configure the logger with all custom log levels
        # self.debug("Logger: __init_custom_log_levels: Configuring custom log levels for Logger class")
        Logger.debug("Logger: __init_custom_log_levels: Configuring custom log levels for Logger class")
        # self.debug(f"Logger: __init_custom_log_levels: Custom Log Level Names List: {custom_names_list}")
        Logger.debug(f"Logger: __init_custom_log_levels: Custom Log Level Names List: {custom_names_list}")
        # self.debug(f"Logger: __init_custom_log_levels: Log Level Numbers Dict: {numbers_dict}")
        Logger.debug(f"Logger: __init_custom_log_levels: Log Level Numbers Dict: {numbers_dict}")
        # self.debug(f"Logger: __init_custom_log_levels: Log Level Methods Dict: {methods_dict}")
        Logger.debug(f"Logger: __init_custom_log_levels: Log Level Methods Dict: {methods_dict}")
        # self.debug(f"Logger: __init_custom_log_levels: Log Allow Log Level Redefinition: {allow_redefinition}")
        Logger.debug(f"Logger: __init_custom_log_levels: Log Allow Log Level Redefinition: {allow_redefinition}")
        for custom_log_level_name in custom_names_list:
            # self.debug(f"Logger: __init_custom_log_levels: Configuring custom log level: {custom_log_level_name}")
            Logger.debug(f"Logger: __init_custom_log_levels: Configuring custom log level: {custom_log_level_name}")

            custom_log_level_number = numbers_dict.get(custom_log_level_name)
            # self.debug(f"Logger: __init_custom_log_levels: Custom log level number for {custom_log_level_name}: {custom_log_level_number}")
            Logger.debug(f"Logger: __init_custom_log_levels: Custom log level number for {custom_log_level_name}: {custom_log_level_number}")
            custom_log_level_method = methods_dict.get(custom_log_level_name)
            # self.debug(f"Logger: __init_custom_log_levels: Custom log level method for {custom_log_level_name}: {custom_log_level_method}")
            Logger.debug(f"Logger: __init_custom_log_levels: Custom log level method for {custom_log_level_name}: {custom_log_level_method}")

            # Validate custom log level names, methods, and numbers
            if not self._init_validate_custom_log_level(
                custom_log_level_name=custom_log_level_name,
                custom_log_level_number=custom_log_level_number,
                custom_log_level_method=custom_log_level_method,
                allow_redefinition=allow_redefinition,
            ):
                # self.warning(f"Logger: __init_custom_log_levels: Warning: Custom log level {custom_log_level_name} is invalid. Skipping...")
                Logger.warning(f"Logger: __init_custom_log_levels: Warning: Custom log level {custom_log_level_name} is invalid. Skipping...")
                continue
            # self.debug(f"Logger: __init_custom_log_levels: Validated Custom log level name: {custom_log_level_name}, number: {custom_log_level_number}, method: {custom_log_level_method}")
            Logger.debug(f"Logger: __init_custom_log_levels: Validated Custom log level name: {custom_log_level_name}, number: {custom_log_level_number}, method: {custom_log_level_method}")

            # Add the custom log level attribute for custom log level name and number
            # self.debug("Logger: __init_custom_log_levels: Add the custom log level attributes for current custom name and number")
            Logger.debug("Logger: __init_custom_log_levels: Add the custom log level attributes for current custom name and number")
            addLevelName(custom_log_level_number, custom_log_level_name)
            # cascor#573: the level set just changed, so the memoised name->number map may hold a
            # negative entry for this very name. Drop it, or every record at this custom level is
            # silently discarded.
            Logger._invalidate_level_cache()

            # Assign the custom log level method to the logger class
            # self.debug(f"Logger: __init_custom_log_levels: Assigning custom log level method: {custom_log_level_method} for custom log level name: {custom_log_level_name}")
            Logger.debug(f"Logger: __init_custom_log_levels: Assigning custom log level method: {custom_log_level_method} for custom log level name: {custom_log_level_name}")
            setattr(
                self,
                custom_log_level_method,
                self._init_log_method(
                    level_number=custom_log_level_number,
                    level_name=custom_log_level_name,
                ),
            )

            # self.info(f"Logger: __init_custom_log_levels: Added custom log level Name: {custom_log_level_name}, Number: {custom_log_level_number}, Method: {custom_log_level_method} for Logger class")
            # Logger.info(f"Logger: __init_custom_log_levels: Added custom log level Name: {custom_log_level_name}, Number: {custom_log_level_number}, Method: {custom_log_level_method} for Logger class")
            Logger.debug(f"Logger: __init_custom_log_levels: Added custom log level Name: {custom_log_level_name}, Number: {custom_log_level_number}, Method: {custom_log_level_method} for Logger class")
            # self.debug(f"Logger: __init_custom_log_levels: Added custom log level method: {getattr(self, custom_log_level_method)} for Logger class")
            Logger.debug(f"Logger: __init_custom_log_levels: Added custom log level method: {getattr(self, custom_log_level_method)} for Logger class")

    ####################################################################################################################################
    # Define a private method to validate custom log level names, numbers, and methods
    def _init_validate_custom_log_level(
        self,
        custom_log_level_name: str = None,
        custom_log_level_number: int = None,
        custom_log_level_method: str = None,
        allow_redefinition: bool = False,
    ) -> bool:
        """
        Description:
            Validate custom log level name, number, and method.
        Args:
            custom_log_level_name: The custom log level name.
            custom_log_level_number: The custom log level number.
            custom_log_level_method: The custom log level method.
            allow_redefinition: Boolean indicating whether to allow redefinition of custom log levels.
        Returns:
            bool: True if the custom log level is valid, False otherwise.
        """
        # Validate the custom log level name, number, and method
        # self.debug(f"Logger: _init_validate_custom_log_level: Validating custom log level: {custom_log_level_name}, number: {custom_log_level_number}, method: {custom_log_level_method}")
        Logger.debug(f"Logger: _init_validate_custom_log_level: Validating custom log level: {custom_log_level_name}, number: {custom_log_level_number}, method: {custom_log_level_method}")
        invalid = False
        if invalid := (custom_log_level_name is None or not isinstance(custom_log_level_name, str)):
            # self.warning(f"Logger: _init_validate_custom_log_level: Custom log level name is invalid for {custom_log_level_name}.")
            Logger.warning(f"Logger: _init_validate_custom_log_level: Custom log level name is invalid for {custom_log_level_name}.")
        elif invalid := (custom_log_level_number is None or not isinstance(custom_log_level_number, int)):
            # self.warning(f"Logger: _init_validate_custom_log_level: Custom log level number is invalid for {custom_log_level_name}.")
            Logger.warning(f"Logger: _init_validate_custom_log_level: Custom log level number is invalid for {custom_log_level_name}.")
        elif invalid := (custom_log_level_method is None or not isinstance(custom_log_level_method, str)):
            # self.warning(f"Logger: _init_validate_custom_log_level: Custom log level method (Name) is invalid for {custom_log_level_name}.")
            Logger.warning(f"Logger: _init_validate_custom_log_level: Custom log level method (Name) is invalid for {custom_log_level_name}.")
        elif invalid := (not allow_redefinition and (hasattr(self, custom_log_level_name) or hasattr(self, str(custom_log_level_number)) or hasattr(self, custom_log_level_method))):
            # self.warning(f"Logger: _init_validate_custom_log_level: Log level redefinition is disabled and Custom log level name, number, or method already exists for {custom_log_level_name}.")
            Logger.warning(f"Logger: _init_validate_custom_log_level: Log level redefinition is disabled and Custom log level name, number, or method already exists for {custom_log_level_name}.")
        else:
            # self.debug(f"Logger: _init_validate_custom_log_level: Custom log level validation for {custom_log_level_name} returned: {not invalid}")
            Logger.debug(f"Logger: _init_validate_custom_log_level: Custom log level validation for {custom_log_level_name} returned: {not invalid}")
        return not invalid  # Return True if the custom log level is valid, False otherwise

    ####################################################################################################################################
    # Define the init method that dynamically generates the named logging method for custom log levels
    def _init_log_method(
        self,
        level_number: int = None,
        level_name: str = None,
    ) -> callable:
        """
        Description:
            Create a custom log method for the custom log level name.
        Args:
            custom_log_level_number: The custom log level number.
            custom_log_level_name: The custom log level name.
        Returns:
            A function that logs a message at the custom log level.
        """
        if level_number is None or level_name is None:
            return lambda message=_LOGGER_LOG_MESSAGE_DEFAULT, *args, **kwargs: None

        # self.debug(f"Logger: _init_log_method: make_log_method: Creating custom log method for level name: {level_name}, level number: {level_number}")
        Logger.debug(f"Logger: _init_log_method: make_log_method: Creating custom log method for level name: {level_name}, level number: {level_number}")

        def log_for_level(
            message: str = _LOGGER_LOG_MESSAGE_DEFAULT,
            *args,
            **kwargs,
        ) -> None:
            """
            Description:
                Log a message at the custom log level.
            Args:
                message: The message to be logged.
                *args: Additional positional arguments.
                **kwargs: Additional keyword arguments.
            Notes:
                This method builds a unique log method for each custom log level defined in the LogConfig class.
                The method is dynamically assigned to the Logger class using setattr, and assigned the name of the custom log level method.
            Returns:
                None
            """
            # This is log level check is being called from the current logger instance (not the Logger class)
            # self.debug("Logger: log_for_level: This is log level check is being called from the current logger instance (not the Logger class)")
            # self.trace("Logger: log_for_level: This is log level check is being called from the current logger instance (not the Logger class)")
            # Logger.debug("Logger: log_for_level: This is log level check is being called from the current logger instance (not the Logger class)")
            if self.isEnabledFor(level_number):
                # Set stacklevel to 2 to skip this wrapper function and point to the actual caller. This ensures the correct file and line number are logged
                # self.debug("Logger: log_for_level: Set stacklevel to 2 to skip this wrapper function and point to the actual caller. This ensures the correct file and line number are logged")
                # self.trace("Logger: log_for_level: Set stacklevel to 2 to skip this wrapper function and point to the actual caller. This ensures the correct file and line number are logged")
                # Logger.debug("Logger: log_for_level: Set stacklevel to 2 to skip this wrapper function and point to the actual caller. This ensures the correct file and line number are logged")
                kwargs.setdefault("stacklevel", 2)
                # Call the logger's log method with the custom log level number
                # self.trace("Logger: log_for_level: Call the logger's log method with the custom log level number")
                # Logger.debug("Logger: log_for_level: Call the logger's log method with the custom log level number")
                self._log(level_number, message, args, **kwargs)

        # Return the log method for the custom log level
        # self.verbose(f"Logger: _init_log_method: Returning log method for custom log level: {level_name}, number: {level_number}")
        # self.verbose(f"Logger: _init_log_method: log_for_level: Returning custom level log Function: {log_for_level}")
        return log_for_level

    def _generate_uuid(self) -> str:
        """
        Description:
            Generate a new UUID for the Logger class.
        Args:
            self: The instance of the class.
        Returns:
            str: The generated UUID.
        """
        new_uuid = str(uuid.uuid4())
        # self.debug(f"Logger: _generate_uuid: Generated new UUID: {new_uuid}")
        Logger.debug(f"Logger: _generate_uuid: Generated new UUID: {new_uuid}")
        return new_uuid

    @classmethod
    def isEnabledFor(cls, level: int) -> bool:
        """
        Description:
            Check if the logger is enabled for the specified log level.

            Defined as a classmethod for consistency with all other Logger
            methods (trace, debug, info, etc.), since Logger is used as a
            class-level singleton via ``self.logger = Logger``.
        Args:
            level: The log level to check.
        Returns:
            bool: True if the logger is enabled for the specified log level, False otherwise.
        """
        # PERF (cascor#573, P1.4 review): resolve through the SAME memo the emit filter uses.
        #
        # cascor#598 memoised ``_filter_by_level`` via ``_resolve_level_number`` and left this
        # guard on the unmemoised path, so the guard became more expensive than the filter it
        # exists to skip -- and than the f-string interpolation it exists to prevent. Measured
        # 2026-09-21 against the real Logger at a disabled level: ``isEnabledFor`` ~1,000-1,300 ns
        # per call, versus ~1,017 ns for the tensor f-string at candidate_unit.py:742 and ~10-60 ns
        # for a hoisted boolean. ``get_level()`` returns a level NAME, so each call re-ran
        # ``_is_valid_level_name`` + ``_get_level_number`` -- five Python frames, three ``.upper()``
        # allocations and two linear scans of an 8-entry dict -- to re-derive a constant.
        #
        # Semantics are unchanged. ``_resolve_level_number(x)`` is
        # ``getLevelNumber(x) if is_valid_level(x) else None``, and ``getLevelNumber`` already
        # returns None for every invalid level -- the equivalence ``is_valid_level``'s own P1.1(c)
        # comment records at :376-379. The None -> NOTSET fallback below is therefore reached in
        # exactly the same cases as before.
        #
        # PLAN PR 2.1: the configured level is the class setting's memoised resolution, a number, so the guard is one
        # dict lookup; ``get_level()`` would map it to a name and back.
        return level >= cls._setting("level")

    ####################################################################################################################################
    # Define the Logger Class Public Update methods
    def update_log_level(self, log_level_name: str = None, log_level: int = None) -> None:
        """
        Description:
            Update the log level for the Logger class.
        Args:
            log_level_name: The name of the log level to be set.
            log_level_number: The numeric value of the log level to be set.
        Returns:
            None
        Notes:
            This method updates the log level for the Logger class based on the provided name or number.
        """
        # self.logger.info("Logger: update_log_level: Updating log level for Logger class")
        self.logger.debug("Logger: update_log_level: Updating log level for Logger class")
        if log_level is not None:
            self.set_log_level(log_level=log_level, sync_level_name=True)
        elif log_level_name is not None:
            self.set_log_level_name(log_level_name=log_level_name, sync_level=True)
        else:
            self.warning("Logger: update_log_level: No valid log level name or number provided. No changes made.")

    ####################################################################################################################################
    # Define the Logger Class Public setter methods

    def set_logger(self, logger: logging.Logger):
        """
        Description:
            Set the logger instance for the Logger class.
        Args:
            self: The instance of the Logger class.
            logger: The logger instance to be set.
        Returns:
            None
        """
        self.logger = logger or None

    def set_log_file_name(self, log_file_name: str):
        """
        Description:
            Set the log file name for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_file_name: The name of the log file to be set.
        Returns:
            None
        """
        self.log_file_name = log_file_name or None

    def set_log_file_path(self, log_file_path: str):
        """
        Description:
            Set the log file path for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_file_path: The path of the log file to be set.
        Returns:
            None
        """
        self.log_file_path = log_file_path or None

    def _set_level(self, level: int = None):
        """
        Description:
            Set the logging level for the Logger class.
        Args:
            self: The instance of the Logger class.
            level: The logging level to be set.
        Returns:
            None
        """
        self.setLevel(level or self.log_level or logging.NOTSET)

    def set_log_level(self, log_level: int = None, sync_level_name: bool = True):
        """
        Description:
            Set the logging level for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_level: The logging level to be set.
            sync_level_name: Boolean indicating whether to synchronize the log level name with the log level.
        Notes:
            If log_level is None or not a valid logging level, it will not change the current log level.
            If sync_level_name is True, it will also set the log level name based on the log level.
        Returns:
            None
        """
        self.log_level = log_level if log_level and self.get_name_from_level(log_level) else None
        self.debug(f"Logger: set_log_level: Completed Setting log level to: {self.log_level}")
        self._set_level(self.log_level)
        if log_level and sync_level_name:
            log_level_name = self.get_name_from_level(log_level) or None
            self.set_log_level_name(
                log_level_name=log_level_name,
                sync_level=False,
            )
        self.debug(f"Logger: set_log_level: Completed Setting log level to: {self.log_level} with name: {self.log_level_name}")

    def set_log_level_name(self, log_level_name: str = None, sync_level: bool = True):
        """
        Description:
            Set the logging level name for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_level_name: The logging level name to be set.
            sync_level: Boolean indicating whether to synchronize the log level with the log level name.
        Notes:
            If log_level_name is None or not a valid logging level name, it will not change the current log level name.
            If sync_level is True, it will also set the log level based on the log level name.
        Returns:
            None
        """
        self.log_level_name = log_level_name if log_level_name and self.get_name_from_level(self.log_level) else None
        self.debug(f"Logger: set_log_level_name: Completed Setting log level name to: {self.log_level_name}")
        if log_level_name and sync_level:
            log_level = self.log_level_numbers_dict.get(log_level_name, logging.NOTSET)
            self.debug(f"Logger: set_log_level_name: Setting log level to: {log_level} for log level name: {log_level_name}")
            self.set_log_level(log_level=log_level, sync_level_name=False)
        self.debug(f"Logger: set_log_level_name: Completed Setting log level name to: {self.log_level_name} with level: {self.log_level}")

    def set_log_date_format(self, log_date_format: str):
        """
        Description:
            Set the log date format for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_date_format: The date format for the log messages.
        Returns:
            None
        """
        self.log_date_format = log_date_format or None

    def set_log_formatter_string(self, log_formatter_string: str):
        """
        Description:
            Set the log formatter string for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_formatter_string: The formatter string for the log messages.
        Returns:
            None
        """
        self.log_formatter_string = log_formatter_string or None

    def set_log_message_default(self, log_message_default: str):
        """
        Description:
            Set the default log message for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_message_default: The default message to be logged if no message is provided.
        Returns:
            None
        """
        self.log_message_default = log_message_default or None

    def set_log_level_custom_names_list(self, log_level_custom_names_list: list[str]):
        """
        Description:
            Set the custom names for the log levels.
        Args:
            self: The instance of the Logger class.
            log_level_custom_names_list: A list of custom names for the log levels.
        Returns:
            None
        """
        self.log_level_custom_names_list = log_level_custom_names_list or None

    def set_log_level_numbers_dict(self, log_level_numbers_dict: dict[str, int]):
        """
        Description:
            Set the log level numbers dictionary for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_level_numbers_dict: A dictionary mapping log level names to their numeric values.
        Returns:
            None
        """
        self.log_level_numbers_dict = log_level_numbers_dict or None

    def set_log_level_methods_dict(self, log_level_methods_dict: dict[str, str]):
        """
        Description:
            Set the log level methods dictionary for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_level_methods_dict: A dictionary mapping log level names to their methods.
        Returns:
            None
        """
        self.log_level_methods_dict = log_level_methods_dict or None

    def set_log_allow_log_level_redefinition(self, log_allow_log_level_redefinition: bool):
        """
        Description:
            Set the log allow log level redefinition flag for the Logger class.
        Args:
            self: The instance of the Logger class.
            log_allow_log_level_redefinition: A boolean indicating if log level redefinition is allowed.
        Returns:
            None
        """
        self.log_allow_log_level_redefinition = log_allow_log_level_redefinition or None

    def set_uuid(self, uuid: str | None):
        """
        Description:
            Set the UUID for the Logger class.
        Args:
            self: The instance of the Logger class.
            uuid: The UUID to be set for the Logger class.
        Returns:
            None
        """
        if not hasattr(self, "uuid") or self.uuid is None:
            self.uuid = (uuid, self._generate_uuid())[uuid is None]  # Generate a new UUID if none is provided
        else:
            self.fatal(f"Logger: set_uuid: Fatal Error: UUID already set: {self.uuid}. Changing UUID is bad Juju.  Exiting...")
            sys.exit(1)

    ####################################################################################################################################
    # Define the Logger Class Public getter methods
    def get_uuid(self) -> str:
        """
        Description:
            Get the UUID for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str: The UUID of the Logger class.
        """
        if self.uuid is None or not hasattr(self, "uuid"):
            self.set_uuid()
        return self.uuid

    def get_logger(self) -> logging.Logger:
        """
        Description:
            Get the logger instance for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            logging.Logger: The logger instance for the Logger class.
        """
        return self

    def get_log_file_name(self) -> str or None:
        """
        Description:
            Get the log file name for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The log file name for the Logger class.
        """
        return self.log_file_name if hasattr(self, "log_file_name") else None

    def get_log_file_path(self) -> str or None:
        """
        Description:
            Get the log file path for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The log file path for the Logger class.
        """
        return self.log_file_path if hasattr(self, "log_file_path") else None

    def _get_level(self) -> int or None:
        """
        Description:
            Get the logging level for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            int or None: The logging level for the Logger class.
        """
        return self.level if hasattr(self, "level") else None

    def get_log_level(self) -> int or None:
        """
        Description:
            Get the log level for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            int or None: The log level for the Logger class.
        """
        return self.log_level if hasattr(self, "log_level") else None

    def get_log_level_name(self) -> str or None:
        """
        Description:
            Get the log level name for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The log level name for the Logger class.
        """
        return self.log_level_name if hasattr(self, "log_level_name") else None

    def get_name_from_level(self, log_level: int) -> str or None:
        """
        Description:
            Get the log level name from the log level number.
        Args:
            self: The instance of the Logger class.
            log_level: The log level number to get the name for.
        Returns:
            str or None: The log level name for the given log level number.
        """
        log_level_name = list(self.log_level_numbers_dict.keys())[list(self.log_level_numbers_dict.values()).index(log_level)] if log_level in self.log_level_numbers_dict.values() else None
        self.debug(f"Logger: get_name_from_level: Returning log level name: {log_level_name} for log level: {log_level}")
        return log_level_name

    def get_log_date_format(self) -> str or None:
        """
        Description:
            Get the log date format for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The log date format for the Logger class.
        """
        return self.log_date_format if hasattr(self, "log_date_format") else None

    def get_log_formatter_string(self) -> str or None:
        """
        Description:
            Get the log formatter string for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The log formatter string for the Logger class.
        """
        return self.log_formatter_string if hasattr(self, "log_formatter_string") else None

    def get_log_message_default(self) -> str or None:
        """
        Description:
            Get the default log message for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            str or None: The default log message for the Logger class.
        """
        return self.log_message_default if hasattr(self, "log_message_default") else None

    def get_log_level_custom_names_list(self) -> list[str] or None:
        """
        Description:
            Get the custom names list for the log levels.
        Args:
            self: The instance of the Logger class.
        Returns:
            list[str] or None: The custom names list for the log levels.
        """
        return self.log_level_custom_names_list if hasattr(self, "log_level_custom_names_list") else None

    def get_log_level_numbers_dict(self) -> dict[str, int] or None:
        """
        Description:
            Get the log level numbers dictionary for the Logger class.
        Args:
            self: The instance of the Logger class
        Returns:
            dict[str, int] or None: The log level numbers dictionary for the Logger class.
        """
        return self.log_level_numbers_dict if hasattr(self, "log_level_numbers_dict") else None

    def get_log_level_methods_dict(self) -> dict[str, str] or None:
        """
        Description:
            Get the log level methods dictionary for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            dict[str, str] or None: The log level methods dictionary for the Logger class.
        """
        return self.log_level_methods_dict if hasattr(self, "log_level_methods_dict") else None

    def get_log_allow_log_level_redefinition(self) -> bool or None:
        """
        Description:
            Get the log allow log level redefinition for the Logger class.
        Args:
            self: The instance of the Logger class.
        Returns:
            bool or None: The log allow log level redefinition for the Logger class.
        """
        return self.log_allow_log_level_redefinition if hasattr(self, "log_allow_log_level_redefinition") else None


########################################################################################################################################
# PLAN PR 2.2 (juniper-ml logging plan; LR-21, LR-86): a per-object logger over the class Logger
########################################################################################################################################
class BoundLogger:
    """One object's logger: the class ``Logger``'s emit path, with the object's own settings over the class's.

    Made by ``Logger.bind(name, level=None)``. The nine methods an object calls move together (P4-DESIGN §11.1): the
    eight emit methods (and ``status``) and ``isEnabledFor`` all read this object's level, so a guard and the record
    behind it can never disagree. A setting left unset is the class's, resolved when used, so a host that sets the
    class level (or ``JUNIPER_CASCOR_LOG_LEVEL``) reaches every object that did not choose its own (LR-86).

    A disabled record returns before the frame and the timestamp are taken, which the class path takes eagerly.
    """

    __slots__ = ("name", "_owner", "_level", "_settings")

    def __init__(self, name: str, owner=None, level=None) -> None:
        self.name = name
        self._owner = Logger if owner is None else owner
        self._settings = {}
        self._level = None
        self.set_level(level)

    def __repr__(self) -> str:
        return f"BoundLogger({self.name!r}, level={self.get_level()!r}, own_level={self._level is not None})"

    # Level: the object's own, else the class's.
    def set_level(self, level=None) -> None:
        """Set this object's level by name or number; ``None``, or a value that is not a cascor level, inherits the class's."""
        self._level = self._owner._resolve_level_number(level) if level is not None else None

    def get_level(self) -> str:
        return self._owner._level_names_by_number[self._threshold()]

    def _threshold(self) -> int:
        return self._level if self._level is not None else self._owner._setting("level")

    def isEnabledFor(self, level: int) -> bool:
        return level >= self._threshold()

    # The other parameters (LR-21: an object setter and getter for each).
    def _set(self, param, value, parse) -> None:
        if value is None:
            self._settings.pop(param, None)
        else:
            self._settings[param] = parse(value)

    def _get(self, param):
        return self._settings[param] if param in self._settings else self._owner._setting(param)

    def set_dir(self, directory=None) -> None:
        self._set("dir", directory, self._owner._parse_dir)

    def get_dir(self) -> pathlib.Path:
        return self._get("dir")

    def set_file(self, file_name=None) -> None:
        self._set("file", file_name, self._owner._parse_file)

    def get_file(self) -> str:
        return self._get("file")

    def set_mode(self, mode=None) -> None:
        self._set("mode", mode, self._owner._parse_mode)

    def get_mode(self) -> str:
        return self._get("mode")

    def set_format(self, log_format=None) -> None:
        self._set("format", log_format, self._owner._parse_format)

    def get_format(self) -> str:
        return self._get("format")

    def set_console(self, console=None) -> None:
        self._set("console", console, self._owner._parse_console)

    def get_console(self) -> bool:
        return self._get("console")

    @property
    def _logging_file(self) -> str:
        return os.path.join(self.get_dir(), _for_this_process(self.get_file()))

    # Emit. ``currentframe()`` is this method's frame; the record names its caller, as the class path does.
    def _emit(self, number, name, message, args, frame) -> None:
        if number >= self._threshold():
            self._owner._log_at_level(frame=frame, tsp=self._owner._tsp(), level=name, message=message, args=args or None, source=self)

    def trace(self, message=None, *args) -> None:
        self._emit(self._owner.TRACE, self._owner._level_trace, message, args, currentframe())

    def verbose(self, message=None, *args) -> None:
        self._emit(self._owner.VERBOSE, self._owner._level_verbose, message, args, currentframe())

    def debug(self, message=None, *args) -> None:
        self._emit(self._owner.DEBUG, self._owner._level_debug, message, args, currentframe())

    def info(self, message=None, *args) -> None:
        self._emit(self._owner.INFO, self._owner._level_info, message, args, currentframe())

    def status(self, message=None, *args) -> None:
        self._emit(self._owner.STATUS, self._owner._level_status, message, args, currentframe())

    def warning(self, message=None, *args) -> None:
        self._emit(self._owner.WARNING, self._owner._level_warning, message, args, currentframe())

    def error(self, message=None, *args) -> None:
        self._emit(self._owner.ERROR, self._owner._level_error, message, args, currentframe())

    def critical(self, message=None, *args) -> None:
        self._emit(self._owner.CRITICAL, self._owner._level_critical, message, args, currentframe())

    def fatal(self, message=None, *args) -> None:
        self._emit(self._owner.FATAL, self._owner._level_fatal, message, args, currentframe())
