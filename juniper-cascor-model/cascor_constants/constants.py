#!/usr/bin/env python
#####################################################################################################################################################################################################
# Project:       Juniper
# Prototype:     Cascade Correlation Neural Network
# File Name:     constants.py
# Author:        Paul Calnon
#
# Date Created:  2025-06-11
# Last Modified: 2026-01-12
# License:       MIT License
# Copyright:     Copyright (c) 2024-2025 Paul Calnon
#
# Description:
#    This file contains constants used in the Cascade Correlation Neural Network implementation.
#
#####################################################################################################################################################################################################
# Notes:
#    - This file defines constants for the Cascade Correlation Neural Network, Spiral Problem, and related classes.
#    - Constants are organized into sections for better readability and maintainability.
#
#####################################################################################################################################################################################################
# References:
#
#####################################################################################################################################################################################################
# TODO :
#
#####################################################################################################################################################################################################
# COMPLETED:
#
#####################################################################################################################################################################################################
import os
import pathlib
import sys

# juniper-logging 0.1.1 (PLAN PR 2.1, LR-10): the one level table every Juniper logger shares. cascor takes its level
# numbers from it rather than restating them, and gains STATUS (22). AUDIT (25) is the audit channel's level, not one a
# cascor record is emitted at, so it is not in cascor's table.
from juniper_logging.levels import LEVELS as _JUNIPER_LOGGING_LEVELS

#####################################################################################################################################################################################################
# Add current and parent dir to Python path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# from cascor_constants.constants_activation.constants_activation import (
#     _PROJECT_MODEL_INPUT_SIZE
# )

from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_ELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_GELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_HARDTANH  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_IDENTITY  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_LEAKY_RELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_RELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SIGMOID  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTMAX  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTPLUS  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTSHRINK  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_TANH  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_TANHSHRINK  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_RELU  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_SIGMOID  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_TANH  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTIONS_LIST  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import _PROJECT_MODEL_ACTIVATION_FUNCTIONS_NAME_LIST  # trunk-ignore(ruff/F401)
from cascor_constants.constants_activation.constants_activation import (
    _PROJECT_MODEL_ACTIVATION_FUNCTION,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_DEFAULT,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_ELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_GELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_HARDTANH,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_IDENTITY,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_LEAKY_RELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_RELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SIGMOID,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTMAX,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTPLUS,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTSHRINK,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANH,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANHSHRINK,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_RELU,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_SIGMOID,
    _PROJECT_MODEL_ACTIVATION_FUNCTION_TANH,
    _PROJECT_MODEL_ACTIVATION_FUNCTIONS_DICT,
)
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_ANOMALY_DUPLICATE_CORR_WINDOW  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_ANOMALY_STALE_CORR_THRESHOLD  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_CANOPY_DEMO_MODE_DISABLED  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_CANOPY_HEALTH_CHECK_URL  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_CANOPY_STARTUP_CHECK_INTERVAL  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_CANOPY_STARTUP_WAIT_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_DATASET_SOURCE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_DECISION_BOUNDARY_RESOLUTION_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_DECISION_BOUNDARY_RESOLUTION_MAX  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_DECISION_BOUNDARY_RESOLUTION_MIN  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_DRAIN_THREAD_JOIN_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HEALTH_CHECK_HTTP_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HTTP_400_BAD_REQUEST  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HTTP_404_NOT_FOUND  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HTTP_413_PAYLOAD_TOO_LARGE  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HTTP_500_INTERNAL_SERVER_ERROR  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_HTTP_503_SERVICE_UNAVAILABLE  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_JUNIPER_DATA_READY_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_JUNIPER_DATA_URL_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_LIFECYCLE_DEFAULT_CANDIDATE_PATIENCE  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_LIFECYCLE_DEFAULT_EPOCHS_MAX  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_LIFECYCLE_DEFAULT_MAX_HIDDEN_UNITS  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_LIFECYCLE_DEFAULT_MAX_ITERATIONS  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_MAX_DATASET_SAMPLES  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_MAX_DATASET_TARGETS  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_MAX_REQUEST_BODY_BYTES  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_METRICS_BUFFER_SIZE  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_ACTIVATION_FUNCTION_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_CANDIDATE_EPOCHS_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_CANDIDATE_LEARNING_RATE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_CANDIDATE_POOL_SIZE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_CORRELATION_THRESHOLD_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_EPOCHS_MAX_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_INIT_OUTPUT_WEIGHTS_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_INPUT_SIZE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_LEARNING_RATE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_MAX_HIDDEN_UNITS_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_MAX_ITERATIONS_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_OUTPUT_EPOCHS_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_OUTPUT_SIZE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_NETWORK_PATIENCE_DEFAULT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_PROCESS_TERMINATION_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_PROGRESS_QUEUE_GET_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_PROGRESS_QUEUE_WAIT_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_RATE_LIMITER_CLEANUP_INTERVAL  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_SELF_HEALTH_CHECK_URL_TEMPLATE  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_SERVICE_DEFAULT_TERMINATE_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_SERVICE_HEALTH_POLL_INTERVAL  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_SERVICE_HEALTH_POLL_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_SERVICE_TERMINATION_TIMEOUT  # noqa: F401
from cascor_constants.constants_api.constants_api_defaults import _PROJECT_API_TLS_MIN_VERSION_DEFAULT  # noqa: F401
from cascor_constants.constants_candidates.constants_candidates import _PROJECT_MODEL_CANDIDATE_DISPLAY_FREQUENCY, _PROJECT_MODEL_CANDIDATE_EARLY_STOPPING, _PROJECT_MODEL_CANDIDATE_EPOCHS, _PROJECT_MODEL_CANDIDATE_POOL_SIZE, _PROJECT_MODEL_CANDIDATE_UNIT_LEARNING_RATE, _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION, _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST, _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_OPTIONS, _PROJECT_MODEL_DISPLAY_FREQUENCY
from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_CONSTANTS_DIR  # trunk-ignore(ruff/F401)
from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_DIR  # trunk-ignore(ruff/F401)
from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_HDF5_CONSTANTS_DIR  # trunk-ignore(ruff/F401)
from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_SOURCE_DIR  # trunk-ignore(ruff/F401)
from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_SNAPSHOTS_DIR
from cascor_constants.constants_logging.constants_logging import _LOGGER_CLASS_LOGGER_LOG_LEVEL_DEFAULT  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FIELD_NAMES_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FIELD_NAMES_LEVELNAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FIELDS_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FIELDS_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FORMAT_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FORMAT_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_LEVELNAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_MESSAGE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_DATA_FIELD_NAMES  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_DESTINATION_NAME_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_DESTINATION_NAME_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_FORMAT_FIELD_NAMES  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_LOG_FORMATTER_STRING_CONSOLE_CONTENT  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_LOG_FORMATTER_STRING_CONSOLE_PREFIX  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_LOG_FORMATTER_STRING_FILE_CONTENT  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_LOG_FORMATTER_STRING_FILE_PREFIX  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELD_NAME_ASCTIME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELD_NAME_FILENAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELD_NAME_LINE_NUMBER  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELD_NAMES_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELD_NAMES_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELDS_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FIELDS_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FORMAT_CONSOLE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FORMAT_FILE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FRAME_FILE_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FRAME_FUNC_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FRAME_LINE_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_FUNCTION_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_LINE_NUMBER  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_PREFIX_NAME  # trunk-ignore(ruff/F401)
from cascor_constants.constants_logging.constants_logging import _LOGGER_CONTENT_FIELD_NAMES_FILE, _LOGGER_CONTENT_FIELD_NAMES_MESSAGE, _LOGGER_LOG_FORMATTER_STRING_CONSOLE, _LOGGER_LOG_FORMATTER_STRING_FILE, _LOGGER_PREFIX_FIELD_NAME_FUNCTION_NAME
from cascor_constants.constants_model.constants_model import _PROJECT_MODEL_OUTPUT_SIZE  # trunk-ignore(ruff/F401)
from cascor_constants.constants_model.constants_model import (
    _PROJECT_MODEL_AUTHKEY,
    _PROJECT_MODEL_BASE_MANAGER_ADDRESS,
    _PROJECT_MODEL_BASE_MANAGER_ADDRESS_IP,
    _PROJECT_MODEL_BASE_MANAGER_ADDRESS_PORT,
    _PROJECT_MODEL_CANDIDATE_CONVERGENCE_THRESHOLD,
    _PROJECT_MODEL_CANDIDATE_PATIENCE,
    _PROJECT_MODEL_CANDIDATE_TRAINING_CONTEXT,
    _PROJECT_MODEL_CONVERGENCE_THRESHOLD,
    _PROJECT_MODEL_CORRELATION_THRESHOLD,
    _PROJECT_MODEL_EPOCH_DISPLAY_FREQUENCY,
    _PROJECT_MODEL_EPOCHS_MAX,
    _PROJECT_MODEL_INIT_OUTPUT_WEIGHTS,
    _PROJECT_MODEL_INPUT_SIZE,
    _PROJECT_MODEL_LEARNING_RATE,
    _PROJECT_MODEL_MAX_HIDDEN_UNITS,
    _PROJECT_MODEL_MAX_ITERATIONS,
    _PROJECT_MODEL_OUTPUT_EPOCHS,
    _PROJECT_MODEL_PATIENCE,
    _PROJECT_MODEL_SHUTDOWN_TIMEOUT,
    _PROJECT_MODEL_STATUS_DISPLAY_FREQUENCY,
    _PROJECT_MODEL_TARGET_ACCURACY,
    _PROJECT_MODEL_TASK_QUEUE_TIMEOUT,
    _PROJECT_MODEL_WORKER_STANDBY_SLEEPYTIME,
    _PROJECT_MODEL_WORKER_THREAD_COUNT,
)
from cascor_constants.constants_problem.constants_problem import (
    _SPIRAL_PROBLEM_CLOCKWISE,
    _SPIRAL_PROBLEM_DEFAULT_ORIGIN,
    _SPIRAL_PROBLEM_DEFAULT_RADIUS,
    _SPIRAL_PROBLEM_DISTRIBUTION_FACTOR,
    _SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT,
    _SPIRAL_PROBLEM_MAX_NEW,
    _SPIRAL_PROBLEM_MAX_ORIG,
    _SPIRAL_PROBLEM_MIN_NEW,
    _SPIRAL_PROBLEM_MIN_ORIG,
    _SPIRAL_PROBLEM_NOISE_FACTOR_DEFAULT,
    _SPIRAL_PROBLEM_NUM_ROTATIONS,
    _SPIRAL_PROBLEM_NUM_SPIRALS,
    _SPIRAL_PROBLEM_NUMBER_POINTS_PER_SPIRAL,
    _SPIRAL_PROBLEM_ORIG_POINTS,
    _SPIRAL_PROBLEM_OUTPUT_SIZE,
    _SPIRAL_PROBLEM_RANDOM_VALUE_SCALE,
    _SPIRAL_PROBLEM_TEST_RATIO,
    _SPIRAL_PROBLEM_TRAIN_RATIO,
    _SPIRAL_PROBLEM_VAL_RATIO,
)

#####################################################################################################################################################################################################
# Explicit re-exports from sub-modules
#####################################################################################################################################################################################################
__all__ = [
    # constants_activation
    "_PROJECT_MODEL_ACTIVATION_FUNCTION",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_DEFAULT",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_ELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_GELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_HARDTANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_IDENTITY",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_LEAKY_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SIGMOID",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTMAX",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTPLUS",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_SOFTSHRINK",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_TANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_NN_TANHSHRINK",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_SIGMOID",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NAME_TANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_ELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_GELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_HARDTANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_IDENTITY",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_LEAKY_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SIGMOID",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTMAX",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTPLUS",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTSHRINK",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANHSHRINK",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_RELU",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_SIGMOID",
    "_PROJECT_MODEL_ACTIVATION_FUNCTION_TANH",
    "_PROJECT_MODEL_ACTIVATION_FUNCTIONS_DICT",
    "_PROJECT_MODEL_ACTIVATION_FUNCTIONS_LIST",
    "_PROJECT_MODEL_ACTIVATION_FUNCTIONS_NAME_LIST",
    # constants_candidates
    "_PROJECT_MODEL_CANDIDATE_DISPLAY_FREQUENCY",
    "_PROJECT_MODEL_CANDIDATE_EARLY_STOPPING",
    "_PROJECT_MODEL_CANDIDATE_EPOCHS",
    "_PROJECT_MODEL_CANDIDATE_PATIENCE",
    "_PROJECT_MODEL_CANDIDATE_POOL_SIZE",
    "_PROJECT_MODEL_CANDIDATE_UNIT_LEARNING_RATE",
    "_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION",
    "_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST",
    "_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_OPTIONS",
    "_PROJECT_MODEL_DISPLAY_FREQUENCY",
    # constants_hdf5
    "_HDF5_PROJECT_CONSTANTS_DIR",
    "_HDF5_PROJECT_DIR",
    "_HDF5_PROJECT_HDF5_CONSTANTS_DIR",
    "_HDF5_PROJECT_SNAPSHOTS_DIR",
    "_HDF5_PROJECT_SOURCE_DIR",
    # constants_logging
    "_LOGGER_CLASS_LOGGER_LOG_LEVEL_DEFAULT",
    "_LOGGER_CONTENT_FIELD_NAMES_CONSOLE",
    "_LOGGER_CONTENT_FIELD_NAMES_FILE",
    "_LOGGER_CONTENT_FIELD_NAMES_LEVELNAME",
    "_LOGGER_CONTENT_FIELD_NAMES_MESSAGE",
    "_LOGGER_CONTENT_FIELDS_CONSOLE",
    "_LOGGER_CONTENT_FIELDS_FILE",
    "_LOGGER_CONTENT_FORMAT_CONSOLE",
    "_LOGGER_CONTENT_FORMAT_FILE",
    "_LOGGER_CONTENT_LEVELNAME",
    "_LOGGER_CONTENT_MESSAGE",
    "_LOGGER_CONTENT_NAME",
    "_LOGGER_DATA_FIELD_NAMES",
    "_LOGGER_DESTINATION_NAME_CONSOLE",
    "_LOGGER_DESTINATION_NAME_FILE",
    "_LOGGER_FORMAT_FIELD_NAMES",
    "_LOGGER_LOG_FORMATTER_STRING_CONSOLE",
    "_LOGGER_LOG_FORMATTER_STRING_CONSOLE_CONTENT",
    "_LOGGER_LOG_FORMATTER_STRING_CONSOLE_PREFIX",
    "_LOGGER_LOG_FORMATTER_STRING_FILE",
    "_LOGGER_LOG_FORMATTER_STRING_FILE_CONTENT",
    "_LOGGER_LOG_FORMATTER_STRING_FILE_PREFIX",
    "_LOGGER_PREFIX_FIELD_NAME_ASCTIME",
    "_LOGGER_PREFIX_FIELD_NAME_FILENAME",
    "_LOGGER_PREFIX_FIELD_NAME_FUNCTION_NAME",
    "_LOGGER_PREFIX_FIELD_NAME_LINE_NUMBER",
    "_LOGGER_PREFIX_FIELD_NAMES_CONSOLE",
    "_LOGGER_PREFIX_FIELD_NAMES_FILE",
    "_LOGGER_PREFIX_FIELDS_CONSOLE",
    "_LOGGER_PREFIX_FIELDS_FILE",
    "_LOGGER_PREFIX_FORMAT_CONSOLE",
    "_LOGGER_PREFIX_FORMAT_FILE",
    "_LOGGER_PREFIX_FRAME_FILE_NAME",
    "_LOGGER_PREFIX_FRAME_FUNC_NAME",
    "_LOGGER_PREFIX_FRAME_LINE_NAME",
    "_LOGGER_PREFIX_FUNCTION_NAME",
    "_LOGGER_PREFIX_LINE_NUMBER",
    "_LOGGER_PREFIX_NAME",
    # constants_model
    "_PROJECT_MODEL_AUTHKEY",
    "_PROJECT_MODEL_BASE_MANAGER_ADDRESS",
    "_PROJECT_MODEL_BASE_MANAGER_ADDRESS_IP",
    "_PROJECT_MODEL_BASE_MANAGER_ADDRESS_PORT",
    "_PROJECT_MODEL_CANDIDATE_TRAINING_CONTEXT",
    "_PROJECT_MODEL_CORRELATION_THRESHOLD",
    "_PROJECT_MODEL_EPOCH_DISPLAY_FREQUENCY",
    "_PROJECT_MODEL_EPOCHS_MAX",
    "_PROJECT_MODEL_INPUT_SIZE",
    "_PROJECT_MODEL_LEARNING_RATE",
    "_PROJECT_MODEL_MAX_HIDDEN_UNITS",
    "_PROJECT_MODEL_OUTPUT_EPOCHS",
    "_PROJECT_MODEL_OUTPUT_SIZE",
    "_PROJECT_MODEL_PATIENCE",
    "_PROJECT_MODEL_SHUTDOWN_TIMEOUT",
    "_PROJECT_MODEL_STATUS_DISPLAY_FREQUENCY",
    "_PROJECT_MODEL_TARGET_ACCURACY",
    "_PROJECT_MODEL_TASK_QUEUE_TIMEOUT",
    "_PROJECT_MODEL_WORKER_STANDBY_SLEEPYTIME",
    "_PROJECT_MODEL_WORKER_THREAD_COUNT",
    # constants_problem
    "_SPIRAL_PROBLEM_CLOCKWISE",
    "_SPIRAL_PROBLEM_DEFAULT_ORIGIN",
    "_SPIRAL_PROBLEM_DEFAULT_RADIUS",
    "_SPIRAL_PROBLEM_DISTRIBUTION_FACTOR",
    "_SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT",
    "_SPIRAL_PROBLEM_MAX_NEW",
    "_SPIRAL_PROBLEM_MAX_ORIG",
    "_SPIRAL_PROBLEM_MIN_NEW",
    "_SPIRAL_PROBLEM_MIN_ORIG",
    "_SPIRAL_PROBLEM_NOISE_FACTOR_DEFAULT",
    "_SPIRAL_PROBLEM_NUM_ROTATIONS",
    "_SPIRAL_PROBLEM_NUM_SPIRALS",
    "_SPIRAL_PROBLEM_NUMBER_POINTS_PER_SPIRAL",
    "_SPIRAL_PROBLEM_ORIG_POINTS",
    "_SPIRAL_PROBLEM_OUTPUT_SIZE",
    "_SPIRAL_PROBLEM_RANDOM_VALUE_SCALE",
    "_SPIRAL_PROBLEM_TEST_RATIO",
    "_SPIRAL_PROBLEM_TRAIN_RATIO",
    "_SPIRAL_PROBLEM_VAL_RATIO",
]

# ##########################################################################################################
# # Define Plotting class Constants to provide reasonable defaults
# # Define SpiralDataset Example Constants for logging
# _SPIRAL_DATASET_PLOTTING_LOG_DATE_FORMAT = _CASCOR_SPIRAL_DATASET_LOG_DATE_FORMAT
# _SPIRAL_DATASET_PLOTTING_LOG_FORMATTER_STRING = _CASCOR_SPIRAL_DATASET_LOG_FORMATTER_STRING
# _SPIRAL_DATASET_PLOTTING_LOG_LEVEL_DEFAULT = logging.INFO
# # _SPIRAL_DATASET_PLOTTING_LOG_LEVEL_DEFAULT = logging.DEBUG
# _SPIRAL_DATASET_PLOTTING_LOG_FILE_PATH_DEFAULT  = _CASCOR_SPIRAL_DATASET_LOG_FILE_PATH_DEFAULT
# #####################################################################################################################################################################################################
# # Define constants for the Cascade Correlation Network
# # Define SpiralDataset Example Constants for logging
# _CASCADE_CORRELATION_NETWORK_LOG_NAME = _CASCOR_SPIRAL_DATASET_LOG_NAME
# _CASCADE_CORRELATION_NETWORK_LOG_DATE_FORMAT = _CASCOR_SPIRAL_DATASET_LOG_DATE_FORMAT
# _CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING = _CASCOR_SPIRAL_DATASET_LOG_FORMATTER_STRING
# _CASCADE_CORRELATION_NETWORK_LOG_DIR = _CASCOR_SPIRAL_DATASET_LOG_DIR_DEFAULT
# _CASCADE_CORRELATION_NETWORK_LOG_FILE_PATH = _CASCOR_SPIRAL_DATASET_LOG_FILE_PATH
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL = _CASCOR_SPIRAL_DATASET_LOG_LEVEL_DEFAULT
# _CASCADE_CORRELATION_NETWORK_PLOT_SOLUTIONS = _CASCOR_SPIRAL_PLOT_SOLUTIONS
# _CASCADE_CORRELATION_NETWORK_INPUT_SIZE = _CASCOR_SPIRAL_DATASET_INPUT_SIZE
# _CASCADE_CORRELATION_NETWORK_OUTPUT_SIZE = _CASCOR_SPIRAL_DATASET_OUTPUT_SIZE
# _CASCADE_CORRELATION_NETWORK_CANDIDATE_POOL_SIZE = _CASCOR_SPIRAL_CANDIDATE_POOL_SIZE
# _CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION = _CASCOR_SPIRAL_ACTIVATION_FUNCTION
# _CASCADE_CORRELATION_NETWORK_LEARNING_RATE = _CASCOR_SPIRAL_LEARNING_RATE
# _CASCADE_CORRELATION_NETWORK_MAX_HIDDEN_UNITS = _CASCOR_SPIRAL_MAX_HIDDEN_UNITS
# # _CASCADE_CORRELATION_NETWORK_CORRELATION_THRESHOLD = 0.4
# # _CASCADE_CORRELATION_NETWORK_CORRELATION_THRESHOLD = 0.125
# # _CASCADE_CORRELATION_NETWORK_CORRELATION_THRESHOLD = 0.05
# _CASCADE_CORRELATION_NETWORK_CORRELATION_THRESHOLD = _CASCOR_SPIRAL_CORRELATION_THRESHOLD
# # _CASCADE_CORRELATION_NETWORK_PATIENCE = 5
# # _CASCADE_CORRELATION_NETWORK_PATIENCE =10
# _CASCADE_CORRELATION_NETWORK_PATIENCE = _CASCOR_SPIRAL_PATIENCE
# _CASCADE_CORRELATION_NETWORK_CANDIDATE_EPOCHS = _CASCOR_SPIRAL_CANDIDATE_EPOCHS
# _CASCADE_CORRELATION_NETWORK_OUTPUT_EPOCHS = _CASCOR_SPIRAL_OUTPUT_EPOCHS
# #####################################################################################################################################################################################################
# # Define constants for the Cascade Correlation Candidate Unit class, Define SpiralDataset Example Constants for logging
# _CANDIDATE_UNIT_LOG_NAME = _CASCOR_SPIRAL_DATASET_LOG_NAME
# _CANDIDATE_UNIT_LOG_DATE_FORMAT = _CASCOR_SPIRAL_DATASET_LOG_DATE_FORMAT
# _CANDIDATE_UNIT_LOG_FORMATTER_STRING = _CASCOR_SPIRAL_DATASET_LOG_FORMATTER_STRING
# _CANDIDATE_UNIT_LOG_DIR = _CASCOR_SPIRAL_DATASET_LOG_DIR_DEFAULT
# _CANDIDATE_UNIT_LOG_FILE_PATH = _CASCOR_SPIRAL_DATASET_LOG_FILE_PATH
# _CANDIDATE_UNIT_LOG_LEVEL_DEFAULT = _CASCOR_SPIRAL_DATASET_LOG_LEVEL_DEFAULT
# _CANDIDATE_UNIT_INPUT_SIZE = _CASCOR_SPIRAL_DATASET_INPUT_SIZE
# _CANDIDATE_UNIT_OUTPUT_SIZE = _CASCOR_SPIRAL_DATASET_OUTPUT_SIZE
# _CANDIDATE_UNIT_ACTIVATION_FUNCTION = torch.tanh
# _CANDIDATE_UNIT_LEARNING_RATE_DEFAULT = _CANDIDATE_UNIT_LEARNING_RATE
# _CANDIDATE_UNIT_EPOCHS_DEFAULT = _CANDIDATE_UNIT_EPOCHS
# #####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define the project directory structure
#####################################################################################################################################################################################################
_PROJECT_CONSTANTS_DIR = pathlib.Path(__file__).parent.resolve()
_PROJECT_SOURCE_DIR = _PROJECT_CONSTANTS_DIR.parent.resolve()
_PROJECT_DIR = _PROJECT_SOURCE_DIR.parent.resolve()

_PROJECT_LOG_DIR_NAME_DEFAULT = "logs"
# Q-6 (CLI experimentation plan §11 / H-7): JUNIPER_CASCOR_LOG_DIR overrides the checkout-shared
# <repo>/logs so a per-run launcher can point this process's file log at its own RUN_DIR/logs.
# Mirrors the W-6 JUNIPER_CASCOR_SNAPSHOTS_DIR override (constants_hdf5.py) in shape and semantics.
#
# Why this is not merely a concurrency nicety: cascor's parent logger writes ONLY to this file --
# stdout carries just candidate-worker lines -- so the markers that decide a run's verdict
# ("Training completed", "Completed solving ...") exist nowhere else. Two cascor processes sharing a
# checkout therefore interleave and rotate away each other's evidence. Not hypothetical: that is how
# the F-P1-3 arm A/B logs were lost when a long-lived service rotated the shared file mid-arc.
#
# Constants resolve at import time, so the override must be in the process env before the first
# cascor_constants import (the launcher exports it before exec). A set-but-blank value is treated as
# unset (the blank-env guard class). Shares one env var with the service tier
# (api/service_launcher.py and api/observability.py, both _resolve_log_dir), which reads it at call
# time so the override holds even on their ImportError fallback path.
_PROJECT_LOG_DIR_OVERRIDE = os.environ.get("JUNIPER_CASCOR_LOG_DIR", "").strip()
#
# LR-40 (juniper-ml logging requirements, cascor#814): an INSTALLED copy -- the juniper-cascor-model
# wheel the distributed worker imports, or any pip install -- has no checkout, and the
# checkout-relative default put its log inside the environment (<env>/lib/python3.14/logs, 305 MB on
# one host). An installed copy defaults to $XDG_STATE_HOME/juniper/juniper-cascor/logs instead
# (~/.local/state/... when unset; LR-C3). A checkout, and the image (which runs from /app/src), keep
# <repo>/logs.
_PROJECT_DIR_IS_INSTALLED = _PROJECT_SOURCE_DIR.name in ("site-packages", "dist-packages") or any(_PROJECT_DIR.is_relative_to(_prefix) for _prefix in {sys.prefix, sys.base_prefix})
if _PROJECT_DIR_IS_INSTALLED:
    _PROJECT_LOG_DIR_CONSTANT = pathlib.Path(os.environ.get("XDG_STATE_HOME", "").strip() or os.path.expanduser("~/.local/state"), "juniper", "juniper-cascor", _PROJECT_LOG_DIR_NAME_DEFAULT)
else:
    _PROJECT_LOG_DIR_CONSTANT = pathlib.Path(_PROJECT_DIR, _PROJECT_LOG_DIR_NAME_DEFAULT)
# _PROJECT_LOG_DIR_CONSTANT is the context's default, the application constant of LR-31; the class Logger resolves
# JUNIPER_CASCOR_LOG_DIR and JUNIPER_LOG_DIR above it when it writes (LR-32). _PROJECT_LOG_DIR_DEFAULT keeps the
# import-time override for the readers that take a fixed path (the service tier's fallback, LogConfig's defaults).
_PROJECT_LOG_DIR_DEFAULT = pathlib.Path(_PROJECT_LOG_DIR_OVERRIDE).expanduser() if _PROJECT_LOG_DIR_OVERRIDE else _PROJECT_LOG_DIR_CONSTANT

_PROJECT_CONFIG_DIR_NAME_DEFAULT = "conf"
_PROJECT_CONFIG_DIR_DEFAULT = pathlib.Path(_PROJECT_DIR, _PROJECT_CONFIG_DIR_NAME_DEFAULT)

_LOGGER_NAME = "juniper"


#####################################################################################################################################################################################################
# Define Global Constants for current Project
_PROJECT_RANDOM_SEED = 42
_PROJECT_RANDOM_MAX_VALUE = 2**32 - 1
_PROJECT_SEQUENCE_MAX_VALUE = 100

_PROJECT_GENERATE_PLOTS_DEFAULT = True
# _PROJECT_GENERATE_PLOTS_DEFAULT = False

_PROJECT_RESIDUAL_ERROR_DEFAULT = float("inf")  # Default value for residual error in CandidateUnit

_PROJECT_CANDIDATE_TRAINING_CONTEXT = _PROJECT_MODEL_CANDIDATE_TRAINING_CONTEXT


#####################################################################################################################################################################################################
# Define the default logging configuration file and its path
_PROJECT_LOG_CONFIG_DIR_NAME_DEFAULT = _PROJECT_CONFIG_DIR_NAME_DEFAULT
# PLAN PR 2.3 (LR-37): the logging YAML ships inside the log_config package, so a checkout, the wheel (where this file's
# parent is site-packages) and the image (which copies only src/) all read the same file. It lived in conf/, which
# neither the wheel nor the image carried, so an installed copy fell back to basic logging.
_PROJECT_LOG_CONFIG_DIR_DEFAULT = pathlib.Path(_PROJECT_SOURCE_DIR, "log_config")

_PROJECT_LOG_LOGGING_CONFIGURED_DEFAULT = False

_PROJECT_LOG_FORMATTER_STRING_FILE = _LOGGER_LOG_FORMATTER_STRING_FILE
_PROJECT_LOG_FORMATTER_STRING_CONSOLE = _LOGGER_LOG_FORMATTER_STRING_CONSOLE

_PROJECT_LOG_FORMATTER_STRING = _PROJECT_LOG_FORMATTER_STRING_CONSOLE
# PLAN PR 2.5 (juniper-ml logging plan; LR-50, LR-53): every writer stamps a record in ISO 8601 UTC with
# milliseconds, (2026-09-01T10:35:59.045Z), juniper-logging's shape. Path A formats a UTC time with this; its ``%f``
# is MILLISECONDS here (Logger._date), not strftime's microseconds. Paths B and C use log_config's UtcFormatter.
_PROJECT_LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

_PROJECT_LOG_CONFIG_FILE_NAME = "logging_config.yaml"
# _PROJECT_LOG_CONFIG_FILE_PATH = pathlib.Path(_PROJECT_LOG_CONFIG_DIR_DEFAULT, _PROJECT_LOG_CONFIG_FILE_NAME)
_PROJECT_LOG_CONFIG_FILE_PATH = _PROJECT_LOG_CONFIG_DIR_DEFAULT
_PROJECT_LOG_MESSAGE_DEFAULT = "Default Message: Log Config Initialized"

_PROJECT_LOG_FILE_EXT = ".log"
_PROJECT_LOG_FILE_NAME_ROOT = "juniper_cascor"
# PLAN PR 2.3 (LR-43, ruling C5): each process writes its own file, the PID in its name. ``{pid}`` is filled when the
# file is written, not at import, so a forked child, which inherits the parent's constants, still writes its own file.
# Rotation appends ``.1``, ``.2`` ... after ``.log`` (juniper_cascor.<pid>.log.1).
_PROJECT_LOG_FILE_NAME = f"{_PROJECT_LOG_FILE_NAME_ROOT}.{{pid}}{_PROJECT_LOG_FILE_EXT}"
# _PROJECT_LOG_FILE_PATH = pathlib.Path(_PROJECT_LOG_DIR_DEFAULT, _PROJECT_LOG_FILE_NAME)
_PROJECT_LOG_FILE_PATH = _PROJECT_LOG_DIR_DEFAULT

# Logger name for the project (used in YAML config)
# _PROJECT_LOGGER_NAME = "juniper"
# _PROJECT_LOG_LEVEL_REDEFINITION = False  # Do Not Allow redefining existing log levels
_PROJECT_LOG_LEVEL_REDEFINITION = True  # Allow redefining existing log levels


#####################################################################################################################################################################################################
# Define Testing status constants for the Juniper Cascor Prototype
#####################################################################################################################################################################################################
_PROJECT_TESTING_SKIPPED_TEST = "🚫"
_PROJECT_TESTING_FAILED_TEST = "❌"
_PROJECT_TESTING_PASSED_TEST = "✅"
_PROJECT_TESTING_UNKNOWN_TEST = "❓"
_PROJECT_TESTING_UNSTABLE_TEST = "✗"
_PROJECT_TESTING_PARTIAL_TEST = "✔"
_PROJECT_TESTING_SUCCESSFUL_TEST = "🎉"


#####################################################################################################################################################################################################
# Define the default logging level, name, and configuration
#############################################################################################S########################################################################################################

#############################################################################################S########################################################################################################
# Define the default logging level names
_PROJECT_LOG_LEVEL_NAME_FATAL = "FATAL"  # Custom level for fatal errors
_PROJECT_LOG_LEVEL_NAME_CRITICAL = "CRITICAL"
_PROJECT_LOG_LEVEL_NAME_ERROR = "ERROR"
_PROJECT_LOG_LEVEL_NAME_WARNING = "WARNING"
_PROJECT_LOG_LEVEL_NAME_STATUS = "STATUS"  # juniper-logging's level between INFO and WARNING (LR-10)
_PROJECT_LOG_LEVEL_NAME_INFO = "INFO"
_PROJECT_LOG_LEVEL_NAME_DEBUG = "DEBUG"
_PROJECT_LOG_LEVEL_NAME_VERBOSE = "VERBOSE"  # Custom level for verbose logging
_PROJECT_LOG_LEVEL_NAME_TRACE = "TRACE"  # Custom level for trace logging


#############################################################################################S########################################################################################################
# Define the logging level names list
_PROJECT_LOG_LEVEL_NAMES_LIST = [
    _PROJECT_LOG_LEVEL_NAME_FATAL,  # Custom level for fatal errors
    _PROJECT_LOG_LEVEL_NAME_CRITICAL,
    _PROJECT_LOG_LEVEL_NAME_ERROR,
    _PROJECT_LOG_LEVEL_NAME_WARNING,
    _PROJECT_LOG_LEVEL_NAME_STATUS,
    _PROJECT_LOG_LEVEL_NAME_INFO,
    _PROJECT_LOG_LEVEL_NAME_DEBUG,
    _PROJECT_LOG_LEVEL_NAME_VERBOSE,  # Custom level for verbose logging
    _PROJECT_LOG_LEVEL_NAME_TRACE,  # Custom level for trace logging
]


#############################################################################################S########################################################################################################
# Define level number constants for all logging levels
# Read from juniper-logging's table, so the numbers cannot drift from every other Juniper logger's (LR-10).
_PROJECT_LOG_LEVEL_NUMBER_FATAL = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_FATAL]  # 60, not stdlib's logging.FATAL
_PROJECT_LOG_LEVEL_NUMBER_CRITICAL = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_CRITICAL]
_PROJECT_LOG_LEVEL_NUMBER_ERROR = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_ERROR]
_PROJECT_LOG_LEVEL_NUMBER_WARNING = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_WARNING]
_PROJECT_LOG_LEVEL_NUMBER_STATUS = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_STATUS]  # 22
_PROJECT_LOG_LEVEL_NUMBER_INFO = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_INFO]
_PROJECT_LOG_LEVEL_NUMBER_DEBUG = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_DEBUG]
_PROJECT_LOG_LEVEL_NUMBER_VERBOSE = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_VERBOSE]  # 5
_PROJECT_LOG_LEVEL_NUMBER_TRACE = _JUNIPER_LOGGING_LEVELS[_PROJECT_LOG_LEVEL_NAME_TRACE]  # 1


#############################################################################################S########################################################################################################
# Define the logging level number list
_PROJECT_LOG_LEVEL_NUMBERS_LIST = [
    _PROJECT_LOG_LEVEL_NUMBER_FATAL,
    _PROJECT_LOG_LEVEL_NUMBER_CRITICAL,
    _PROJECT_LOG_LEVEL_NUMBER_ERROR,
    _PROJECT_LOG_LEVEL_NUMBER_WARNING,
    _PROJECT_LOG_LEVEL_NUMBER_STATUS,
    _PROJECT_LOG_LEVEL_NUMBER_INFO,
    _PROJECT_LOG_LEVEL_NUMBER_DEBUG,
    _PROJECT_LOG_LEVEL_NUMBER_VERBOSE,
    _PROJECT_LOG_LEVEL_NUMBER_TRACE,
]
#############################################################################################S########################################################################################################


#############################################################################################S########################################################################################################
# Define project logging data structure to enable custom logging levels
#############################################################################################S########################################################################################################
# Define the logging level methods list
_PROJECT_LOG_LEVEL_METHODS_LIST = [m.lower() for m in _PROJECT_LOG_LEVEL_NAMES_LIST]


#####################################################################################################################################################################################################
# Define the logging levels dictionaries
_PROJECT_LOG_LEVEL_METHODS_DICT = dict(zip(_PROJECT_LOG_LEVEL_NAMES_LIST, _PROJECT_LOG_LEVEL_METHODS_LIST, strict=False))
_PROJECT_LOG_LEVEL_NUMBERS_DICT = dict(zip(_PROJECT_LOG_LEVEL_NAMES_LIST, _PROJECT_LOG_LEVEL_NUMBERS_LIST, strict=False))


#####################################################################################################################################################################################################
# Define the custom logging level lists
_PROJECT_LOG_LEVEL_CUSTOM_NAMES_LIST = [
    _PROJECT_LOG_LEVEL_NAME_TRACE,
    _PROJECT_LOG_LEVEL_NAME_VERBOSE,
    _PROJECT_LOG_LEVEL_NAME_STATUS,
    _PROJECT_LOG_LEVEL_NAME_FATAL,
]

# _PROJECT_LOG_LEVEL_CUSTOM_METHODS_LIST = [_PROJECT_LOG_LEVEL_METHODS_DICT[n] for n in _PROJECT_LOG_LEVEL_CUSTOM_NAMES_LIST]
# _PROJECT_LOG_LEVEL_CUSTOM_NUMBERS_LIST = [_PROJECT_LOG_LEVEL_NUMBERS_DICT[n] for n in _PROJECT_LOG_LEVEL_CUSTOM_NAMES_LIST]


#####################################################################################################################################################################################################
# Define the default logging level Name for the Project.
#     NOTE: This must be set to an existing predefined logging level because it is used while logging is being initialized and configured and before custom logging levels are added.
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_FATAL #     NOTE: This must be set to an existing predefined logging level
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_CRITICAL #  NOTE: This must be set to an existing predefined logging level
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_ERROR #     NOTE: This must be set to an existing predefined logging level
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_WARNING #   NOTE: This must be set to an existing predefined logging level
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_INFO  #      NOTE: This must be set to an existing predefined logging level
# _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_DEBUG #       NOTE: This must be set to an existing predefined logging level

#####################################################################################################################################################################################################
# CASCOR-P2-003 / CFG-03 / CFG-05: Environment variable override for log level
# Supports: JUNIPER_CASCOR_LOG_LEVEL (preferred — matches the ecosystem
# ``JUNIPER_CASCOR_*`` env-prefix convention used by the pydantic
# ``Settings`` class in ``src/api/settings.py``) and the legacy
# unprefixed ``CASCOR_LOG_LEVEL`` (deprecated, accepted with a
# ``DeprecationWarning`` so existing deployments are not broken; will
# be removed in a future release).
# Valid values: TRACE, VERBOSE, DEBUG, INFO, WARNING, ERROR, CRITICAL, FATAL
# Example: export JUNIPER_CASCOR_LOG_LEVEL=WARNING (for quieter production/benchmarking mode)
# Example: export JUNIPER_CASCOR_LOG_LEVEL=DEBUG (for verbose debugging)


def _resolve_log_level_env() -> str:
    """CFG-05: pick the log-level env var, preferring the prefixed name.

    Historically the bootstrap log-level override read the standalone
    ``CASCOR_LOG_LEVEL`` env var, while ``Settings.log_level`` (the
    pydantic-validated runtime config) reads the prefixed
    ``JUNIPER_CASCOR_LOG_LEVEL`` via
    ``env_prefix='JUNIPER_CASCOR_'``. Two env vars for the same
    feature is operator-hostile — converge on the prefixed name (the
    ecosystem convention) and keep ``CASCOR_LOG_LEVEL`` accepted with
    a ``DeprecationWarning`` so existing deployments are not broken
    by this change. The next major release should drop the legacy
    name.

    Returns:
        The uppercase log-level string (e.g. ``"DEBUG"``), or the
        empty string if neither env var is set (the downstream
        validation block then falls back to ``INFO``).

    Precedence:
        1. ``JUNIPER_CASCOR_LOG_LEVEL`` — preferred; matches the
           ecosystem env-prefix convention and the pydantic Settings
           field.
        2. ``CASCOR_LOG_LEVEL`` — legacy; accepted with a
           ``DeprecationWarning``.

    When both are set:
        - Same value (case-insensitive) -> no warning, prefixed name
          wins (no-op).
        - Different values -> stderr line warning of split-config
          drift; prefixed name wins.
    """
    prefixed = os.environ.get("JUNIPER_CASCOR_LOG_LEVEL", "").upper()
    legacy = os.environ.get("CASCOR_LOG_LEVEL", "").upper()
    if not prefixed and legacy:
        import warnings as _cfg_05_warnings

        _cfg_05_warnings.warn(
            "CASCOR_LOG_LEVEL is deprecated; set JUNIPER_CASCOR_LOG_LEVEL instead. CASCOR_LOG_LEVEL will be removed in a future release. Until then, the legacy variable continues to work but the prefixed form takes precedence whenever both are set.",
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy
    if prefixed and legacy and prefixed != legacy:
        # Both set with different values — the prefixed one wins.
        # Tell the operator on stderr so split-config drift is
        # visible at startup.
        import sys as _cfg_05_sys

        print(
            "[juniper-cascor] CFG-05 WARNING: both JUNIPER_CASCOR_LOG_LEVEL and CASCOR_LOG_LEVEL are set to different values; JUNIPER_CASCOR_LOG_LEVEL takes precedence. Unset CASCOR_LOG_LEVEL to silence this message.",
            file=_cfg_05_sys.stderr,
        )
    return prefixed


_CASCOR_LOG_LEVEL_ENV = _resolve_log_level_env()

# Validate and apply environment variable override if set
if _CASCOR_LOG_LEVEL_ENV and _CASCOR_LOG_LEVEL_ENV in _PROJECT_LOG_LEVEL_NUMBERS_DICT:
    _PROJECT_LOG_LEVEL_NAME_DEFAULT = _CASCOR_LOG_LEVEL_ENV
else:
    # Fallback to INFO if env var not set or invalid
    _PROJECT_LOG_LEVEL_NAME_DEFAULT = _PROJECT_LOG_LEVEL_NAME_INFO

_PROJECT_LOG_LEVEL_DEFAULT = _PROJECT_LOG_LEVEL_NUMBERS_DICT[_PROJECT_LOG_LEVEL_NAME_DEFAULT]  # NOTE: This must be set to an existing predefined logging level


#####################################################################################################################################################################################################
# Define the default logging level for the Project.  This is the log level used when logging is being initialized and configured.
#     NOTE: This must be set to an existing predefined logging level
_PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT  # NOTE: This must be set to an existing predefined logging level
#
_PROJECT_LOG_LEVEL_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NUMBERS_DICT[_PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG]  # NOTE: This must be set to an existing predefined logging level
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the Cascor class used to generate the Two Spiral Problem Dataset
#####################################################################################################################################################################################################
_CASCOR_ACTIVATION_FUNCTION = _PROJECT_MODEL_ACTIVATION_FUNCTION
_CASCOR_ACTIVATION_FUNCTION_DEFAULT = _PROJECT_MODEL_ACTIVATION_FUNCTION_DEFAULT
_CASCOR_ACTIVATION_FUNCTION_NAME = _PROJECT_MODEL_ACTIVATION_FUNCTION_NAME
_CASCOR_ACTIVATION_FUNCTIONS_DICT = _PROJECT_MODEL_ACTIVATION_FUNCTIONS_DICT

_CASCOR_CANDIDATE_DISPLAY_FREQUENCY = _PROJECT_MODEL_CANDIDATE_DISPLAY_FREQUENCY
_CASCOR_CANDIDATE_EPOCHS = _PROJECT_MODEL_CANDIDATE_EPOCHS
_CASCOR_CANDIDATE_LEARNING_RATE = _PROJECT_MODEL_CANDIDATE_UNIT_LEARNING_RATE
_CASCOR_CANDIDATE_POOL_SIZE = _PROJECT_MODEL_CANDIDATE_POOL_SIZE
_CASCOR_CORRELATION_THRESHOLD = _PROJECT_MODEL_CORRELATION_THRESHOLD
_CASCOR_DEFAULT_ORIGIN = _SPIRAL_PROBLEM_DEFAULT_ORIGIN
_CASCOR_DEFAULT_RADIUS = _SPIRAL_PROBLEM_DEFAULT_RADIUS
_CASCOR_DISPLAY_FREQUENCY = _PROJECT_MODEL_DISPLAY_FREQUENCY
_CASCOR_DISTRIBUTION_FACTOR = _SPIRAL_PROBLEM_DISTRIBUTION_FACTOR
_CASCOR_EPOCH_DISPLAY_FREQUENCY = _PROJECT_MODEL_EPOCH_DISPLAY_FREQUENCY
_CASCOR_EPOCHS_MAX = _PROJECT_MODEL_EPOCHS_MAX
_CASCOR_MAX_ITERATIONS = _PROJECT_MODEL_MAX_ITERATIONS
_CASCOR_INIT_OUTPUT_WEIGHTS = _PROJECT_MODEL_INIT_OUTPUT_WEIGHTS
_CASCOR_GENERATE_PLOTS_DEFAULT = _SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT
_CASCOR_INPUT_SIZE = _PROJECT_MODEL_INPUT_SIZE
_CASCOR_LEARNING_RATE = _PROJECT_MODEL_LEARNING_RATE
_CASCOR_LOG_CONFIG_FILE_NAME = _PROJECT_LOG_CONFIG_FILE_NAME
_CASCOR_LOG_CONFIG_FILE_PATH = _PROJECT_LOG_CONFIG_FILE_PATH
_CASCOR_LOG_LEVEL_CUSTOM_NAMES_LIST = _PROJECT_LOG_LEVEL_CUSTOM_NAMES_LIST
_CASCOR_LOG_LEVEL_METHODS_DICT = _PROJECT_LOG_LEVEL_METHODS_DICT
_CASCOR_LOG_LEVEL_METHODS_LIST = _PROJECT_LOG_LEVEL_METHODS_LIST
_CASCOR_LOG_LEVEL_NAMES_LIST = _PROJECT_LOG_LEVEL_NAMES_LIST
_CASCOR_LOG_LEVEL_NUMBERS_DICT = _PROJECT_LOG_LEVEL_NUMBERS_DICT
_CASCOR_LOG_LEVEL_NUMBERS_LIST = _PROJECT_LOG_LEVEL_NUMBERS_LIST
_CASCOR_LOG_LEVEL_REDEFINITION = _PROJECT_LOG_LEVEL_REDEFINITION
_CASCOR_LOG_MESSAGE_DEFAULT = _PROJECT_LOG_MESSAGE_DEFAULT
_CASCOR_MAX_HIDDEN_UNITS = _PROJECT_MODEL_MAX_HIDDEN_UNITS
_CASCOR_MAX_NEW = _SPIRAL_PROBLEM_MAX_NEW
_CASCOR_MAX_ORIG = _SPIRAL_PROBLEM_MAX_ORIG
_CASCOR_MIN_NEW = _SPIRAL_PROBLEM_MIN_NEW
_CASCOR_MIN_ORIG = _SPIRAL_PROBLEM_MIN_ORIG
_CASCOR_NOISE_FACTOR_DEFAULT = _SPIRAL_PROBLEM_NOISE_FACTOR_DEFAULT
_CASCOR_NUM_ROTATIONS = _SPIRAL_PROBLEM_NUM_ROTATIONS
_CASCOR_NUM_SPIRALS = _SPIRAL_PROBLEM_NUM_SPIRALS
_CASCOR_CLOCKWISE = _SPIRAL_PROBLEM_CLOCKWISE
_CASCOR_NUMBER_POINTS_PER_SPIRAL = _SPIRAL_PROBLEM_NUMBER_POINTS_PER_SPIRAL
_CASCOR_ORIG_POINTS = _SPIRAL_PROBLEM_ORIG_POINTS
_CASCOR_OUTPUT_EPOCHS = _PROJECT_MODEL_OUTPUT_EPOCHS
_CASCOR_OUTPUT_SIZE = _SPIRAL_PROBLEM_OUTPUT_SIZE
_CASCOR_PATIENCE = _PROJECT_MODEL_PATIENCE
_CASCOR_CONVERGENCE_THRESHOLD = _PROJECT_MODEL_CONVERGENCE_THRESHOLD
_CASCOR_CANDIDATE_CONVERGENCE_THRESHOLD = _PROJECT_MODEL_CANDIDATE_CONVERGENCE_THRESHOLD
_CASCOR_CANDIDATE_PATIENCE = _PROJECT_MODEL_CANDIDATE_PATIENCE
_CASCOR_CANDIDATE_WEIGHT_SELECTION = _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION
_CASCOR_RANDOM_SEED = _PROJECT_RANDOM_SEED
_CASCOR_RANDOM_VALUE_SCALE = _SPIRAL_PROBLEM_RANDOM_VALUE_SCALE
_CASCOR_STATUS_DISPLAY_FREQUENCY = _PROJECT_MODEL_STATUS_DISPLAY_FREQUENCY
_CASCOR_TEST_RATIO = _SPIRAL_PROBLEM_TEST_RATIO
_CASCOR_TRAIN_RATIO = _SPIRAL_PROBLEM_TRAIN_RATIO
_CASCOR_VAL_RATIO = _SPIRAL_PROBLEM_VAL_RATIO


#####################################################################################################################################################################################################
# Define constants for Cascor class logging
_CASCOR_LOG_DATE_FORMAT = _PROJECT_LOG_DATE_FORMAT
_CASCOR_LOG_FILE_NAME = _PROJECT_LOG_FILE_NAME
_CASCOR_LOG_FILE_PATH = _PROJECT_LOG_FILE_PATH

_CASCOR_LOG_FORMATTER_STRING = _PROJECT_LOG_FORMATTER_STRING
_CASCOR_LOG_FORMATTER_STRING_CONSOLE = _PROJECT_LOG_FORMATTER_STRING_CONSOLE
_CASCOR_LOG_FORMATTER_STRING_FILE = _PROJECT_LOG_FORMATTER_STRING_FILE


#####################################################################################################################################################################################################
# Define the constants for the Cascor class during logging initialization and configuration
#     NOTE:  To adjust log level for the Cascor class during logging initialization and configuration, change the following line(s):
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
_CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT

_CASCOR_LOG_LEVEL_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NUMBERS_DICT[_CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the constants for the default logging level for the Cascor class
#     NOTE: To adjust log level for the Cascor class, change the following line(s):
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
_CASCOR_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT  # WARNING: This default prevents other classes from defining custom log levels as defaults--unless explicitly set in these classes Logging Constants.

_CASCOR_LOG_LEVEL = _CASCOR_LOG_LEVEL_NUMBERS_DICT[_CASCOR_LOG_LEVEL_NAME]
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the SpiralProblem class, constants_problem.py file
#####################################################################################################################################################################################################
_SPIRAL_PROBLEM_ACTIVATION_FUNCTION = _CASCOR_ACTIVATION_FUNCTION
_SPIRAL_PROBLEM_ACTIVATION_FUNCTION_DEFAULT = _CASCOR_ACTIVATION_FUNCTION_DEFAULT
_SPIRAL_PROBLEM_ACTIVATION_FUNCTION_NAME = _CASCOR_ACTIVATION_FUNCTION_NAME
_SPIRAL_PROBLEM_ACTIVATION_FUNCTIONS_DICT = _CASCOR_ACTIVATION_FUNCTIONS_DICT

_SPIRAL_PROBLEM_CANDIDATE_DISPLAY_FREQUENCY = _CASCOR_CANDIDATE_DISPLAY_FREQUENCY
_SPIRAL_PROBLEM_CANDIDATE_LEARNING_RATE = _CASCOR_CANDIDATE_LEARNING_RATE
_SPIRAL_PROBLEM_CANDIDATE_POOL_SIZE = _CASCOR_CANDIDATE_POOL_SIZE
_SPIRAL_PROBLEM_CANDIDATE_EPOCHS = _CASCOR_CANDIDATE_EPOCHS
_SPIRAL_PROBLEM_CORRELATION_THRESHOLD = _CASCOR_CORRELATION_THRESHOLD
_SPIRAL_PROBLEM_DISPLAY_FREQUENCY = _CASCOR_DISPLAY_FREQUENCY
_SPIRAL_PROBLEM_EPOCH_DISPLAY_FREQUENCY = _CASCOR_EPOCH_DISPLAY_FREQUENCY
_SPIRAL_PROBLEM_EPOCHS_MAX = _CASCOR_EPOCHS_MAX
_SPIRAL_PROBLEM_MAX_ITERATIONS = _CASCOR_MAX_ITERATIONS
_SPIRAL_PROBLEM_INIT_OUTPUT_WEIGHTS = _CASCOR_INIT_OUTPUT_WEIGHTS
# Define constants for the Cascade Correlation Network, generate plots
# _SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT = False
# _SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT = True
_SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT = _CASCOR_GENERATE_PLOTS_DEFAULT
# Define Input and Output Sizes for the Cascade Correlation Network Model
_SPIRAL_PROBLEM_INPUT_SIZE = _CASCOR_INPUT_SIZE
_SPIRAL_PROBLEM_INPUT_SIZE_DEFAULT = _CASCOR_INPUT_SIZE
_SPIRAL_PROBLEM_LEARNING_RATE = _CASCOR_LEARNING_RATE
_SPIRAL_PROBLEM_LOG_CONFIG_FILE_NAME = _PROJECT_LOG_CONFIG_FILE_NAME
_SPIRAL_PROBLEM_LOG_CONFIG_FILE_PATH = _PROJECT_LOG_CONFIG_FILE_PATH
_SPIRAL_PROBLEM_LOG_LEVEL_CUSTOM_NAMES_LIST = _CASCOR_LOG_LEVEL_CUSTOM_NAMES_LIST
_SPIRAL_PROBLEM_LOG_LEVEL_METHODS_DICT = _CASCOR_LOG_LEVEL_METHODS_DICT
_SPIRAL_PROBLEM_LOG_LEVEL_METHODS_LIST = _CASCOR_LOG_LEVEL_METHODS_LIST
_SPIRAL_PROBLEM_LOG_LEVEL_NAMES_LIST = _CASCOR_LOG_LEVEL_NAMES_LIST
_SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_DICT = _CASCOR_LOG_LEVEL_NUMBERS_DICT
_SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_LIST = _CASCOR_LOG_LEVEL_NUMBERS_LIST
_SPIRAL_PROBLEM_LOG_LEVEL_REDEFINITION = _CASCOR_LOG_LEVEL_REDEFINITION
_SPIRAL_PROBLEM_LOG_MESSAGE_DEFAULT = _CASCOR_LOG_MESSAGE_DEFAULT
_SPIRAL_PROBLEM_MAX_HIDDEN_UNITS = _CASCOR_MAX_HIDDEN_UNITS
_SPIRAL_PROBLEM_MAX_NEW = _CASCOR_MAX_NEW
_SPIRAL_PROBLEM_MAX_ORIG = _CASCOR_MAX_ORIG
_SPIRAL_PROBLEM_MIN_NEW = _CASCOR_MIN_NEW
_SPIRAL_PROBLEM_MIN_ORIG = _CASCOR_MIN_ORIG
_SPIRAL_PROBLEM_ORIG_POINTS = _CASCOR_ORIG_POINTS
_SPIRAL_PROBLEM_OUTPUT_EPOCHS = _CASCOR_OUTPUT_EPOCHS
_SPIRAL_PROBLEM_OUTPUT_SIZE = _CASCOR_OUTPUT_SIZE
_SPIRAL_PROBLEM_OUTPUT_SIZE_DEFAULT = _CASCOR_OUTPUT_SIZE
_SPIRAL_PROBLEM_PATIENCE = _CASCOR_PATIENCE
_SPIRAL_PROBLEM_CONVERGENCE_THRESHOLD = _CASCOR_CONVERGENCE_THRESHOLD
_SPIRAL_PROBLEM_CANDIDATE_CONVERGENCE_THRESHOLD = _CASCOR_CANDIDATE_CONVERGENCE_THRESHOLD
_SPIRAL_PROBLEM_CANDIDATE_PATIENCE = _CASCOR_CANDIDATE_PATIENCE
_SPIRAL_PROBLEM_CANDIDATE_WEIGHT_SELECTION = _CASCOR_CANDIDATE_WEIGHT_SELECTION
_SPIRAL_PROBLEM_RANDOM_SEED = _PROJECT_RANDOM_SEED
_SPIRAL_PROBLEM_AUTHKEY = _PROJECT_MODEL_AUTHKEY
_SPIRAL_PROBLEM_BASE_MANAGER_ADDRESS = _PROJECT_MODEL_BASE_MANAGER_ADDRESS
_SPIRAL_PROBLEM_BASE_MANAGER_ADDRESS_IP = _PROJECT_MODEL_BASE_MANAGER_ADDRESS_IP
_SPIRAL_PROBLEM_BASE_MANAGER_ADDRESS_PORT = _PROJECT_MODEL_BASE_MANAGER_ADDRESS_PORT
_SPIRAL_PROBLEM_STATUS_DISPLAY_FREQUENCY = _CASCOR_STATUS_DISPLAY_FREQUENCY
_SPIRAL_PROBLEM_TEST_RATIO = _CASCOR_TEST_RATIO
_SPIRAL_PROBLEM_TRAIN_RATIO = _CASCOR_TRAIN_RATIO
_SPIRAL_PROBLEM_VAL_RATIO = _CASCOR_VAL_RATIO


#####################################################################################################################################################################################################
# Define constants for the SpiralProblem class, logging
_SPIRAL_PROBLEM_LOG_DATE_FORMAT = _PROJECT_LOG_DATE_FORMAT
_SPIRAL_PROBLEM_LOG_FILE_NAME = _PROJECT_LOG_FILE_NAME
_SPIRAL_PROBLEM_LOG_FILE_PATH = _PROJECT_LOG_FILE_PATH

_SPIRAL_PROBLEM_LOG_FORMATTER_STRING = _CASCOR_LOG_FORMATTER_STRING
_SPIRAL_PROBLEM_LOG_FORMATTER_STRING_CONSOLE = _CASCOR_LOG_FORMATTER_STRING_CONSOLE
_SPIRAL_PROBLEM_LOG_FORMATTER_STRING_FILE = _CASCOR_LOG_FORMATTER_STRING_FILE


#####################################################################################################################################################################################################
# Define the constants for the SpiralProblem class during logging initialization and configuration
#     NOTE:  To adjust log level for the SpiralProblem class during logging initialization and configuration, change the following line(s):
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT
_SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG

_SPIRAL_PROBLEM_LOG_LEVEL_LOGGING_CONFIG = _SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_DICT[_SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the constants for the default logging level for the SpiralProblem class
#     NOTE:  To adjust log level for the SpiralProblem class, change the following line(s):
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
# _SPIRAL_PROBLEM_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT
_SPIRAL_PROBLEM_LOG_LEVEL_NAME = _CASCOR_LOG_LEVEL_NAME

_SPIRAL_PROBLEM_LOG_LEVEL = _SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_DICT[_SPIRAL_PROBLEM_LOG_LEVEL_NAME]

# Alias for backward compatibility with check.py
_SPIRAL_PROBLEM_LOGLEVEL_DEFAULT = _SPIRAL_PROBLEM_LOG_LEVEL
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the CascadeCorrelationNetwork class, cascade_correlation.py file
#####################################################################################################################################################################################################
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION = _SPIRAL_PROBLEM_ACTIVATION_FUNCTION
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_DEFAULT = _SPIRAL_PROBLEM_ACTIVATION_FUNCTION_DEFAULT
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NAME = _SPIRAL_PROBLEM_ACTIVATION_FUNCTION_NAME
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTIONS_DICT = _SPIRAL_PROBLEM_ACTIVATION_FUNCTIONS_DICT

_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_IDENTITY = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_IDENTITY
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_TANH = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANH
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_SIGMOID = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SIGMOID
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_RELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_RELU
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_LEAKY_RELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_LEAKY_RELU
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_ELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_ELU
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_SELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SELU
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_GELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_GELU
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_SOFTMAX = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTMAX
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_SOFTPLUS = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTPLUS
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_HARDTANH = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_HARDTANH
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_SOFTSHRINK = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_SOFTSHRINK
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NN_TANHSHRINK = _PROJECT_MODEL_ACTIVATION_FUNCTION_NN_TANHSHRINK
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_TANH = _PROJECT_MODEL_ACTIVATION_FUNCTION_TANH
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_SIGMOID = _PROJECT_MODEL_ACTIVATION_FUNCTION_SIGMOID
_CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_RELU = _PROJECT_MODEL_ACTIVATION_FUNCTION_RELU

_CASCADE_CORRELATION_NETWORK_CANDIDATE_DISPLAY_FREQUENCY = _SPIRAL_PROBLEM_CANDIDATE_DISPLAY_FREQUENCY
_CASCADE_CORRELATION_NETWORK_CANDIDATE_EPOCHS = _SPIRAL_PROBLEM_CANDIDATE_EPOCHS
_CASCADE_CORRELATION_NETWORK_CANDIDATE_LEARNING_RATE = _SPIRAL_PROBLEM_CANDIDATE_LEARNING_RATE
_CASCADE_CORRELATION_NETWORK_CANDIDATE_POOL_SIZE = _SPIRAL_PROBLEM_CANDIDATE_POOL_SIZE
_CASCADE_CORRELATION_NETWORK_DISPLAY_FREQUENCY = _SPIRAL_PROBLEM_DISPLAY_FREQUENCY
_CASCADE_CORRELATION_NETWORK_EPOCH_DISPLAY_FREQUENCY = _SPIRAL_PROBLEM_EPOCH_DISPLAY_FREQUENCY
_CASCADE_CORRELATION_NETWORK_EPOCHS_MAX = _SPIRAL_PROBLEM_EPOCHS_MAX
_CASCADE_CORRELATION_NETWORK_MAX_ITERATIONS = _SPIRAL_PROBLEM_MAX_ITERATIONS
_CASCADE_CORRELATION_NETWORK_INIT_OUTPUT_WEIGHTS = _SPIRAL_PROBLEM_INIT_OUTPUT_WEIGHTS
_CASCADE_CORRELATION_NETWORK_GENERATE_PLOTS = _SPIRAL_PROBLEM_GENERATE_PLOTS_DEFAULT
_CASCADE_CORRELATION_NETWORK_INPUT_SIZE = _SPIRAL_PROBLEM_INPUT_SIZE_DEFAULT
_CASCADE_CORRELATION_NETWORK_LEARNING_RATE = _SPIRAL_PROBLEM_LEARNING_RATE
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_CUSTOM_NAMES_LIST = _SPIRAL_PROBLEM_LOG_LEVEL_CUSTOM_NAMES_LIST
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_METHODS_DICT = _SPIRAL_PROBLEM_LOG_LEVEL_METHODS_DICT
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_METHODS_LIST = _SPIRAL_PROBLEM_LOG_LEVEL_METHODS_LIST
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAMES_LIST = _SPIRAL_PROBLEM_LOG_LEVEL_NAMES_LIST
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_DICT = _SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_DICT
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_LIST = _SPIRAL_PROBLEM_LOG_LEVEL_NUMBERS_LIST
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_REDEFINITION = _SPIRAL_PROBLEM_LOG_LEVEL_REDEFINITION
_CASCADE_CORRELATION_NETWORK_LOG_MESSAGE_DEFAULT = _SPIRAL_PROBLEM_LOG_MESSAGE_DEFAULT
_CASCADE_CORRELATION_NETWORK_MAX_HIDDEN_UNITS = _SPIRAL_PROBLEM_MAX_HIDDEN_UNITS
_CASCADE_CORRELATION_NETWORK_NODE_CORRELATION_THRESHOLD = _SPIRAL_PROBLEM_CORRELATION_THRESHOLD
_CASCADE_CORRELATION_NETWORK_OUTPUT_EPOCHS = _SPIRAL_PROBLEM_OUTPUT_EPOCHS
_CASCADE_CORRELATION_NETWORK_OUTPUT_SIZE = _SPIRAL_PROBLEM_OUTPUT_SIZE_DEFAULT
_CASCADE_CORRELATION_NETWORK_PATIENCE = _SPIRAL_PROBLEM_PATIENCE
_CASCADE_CORRELATION_NETWORK_CONVERGENCE_THRESHOLD = _SPIRAL_PROBLEM_CONVERGENCE_THRESHOLD
_CASCADE_CORRELATION_NETWORK_CANDIDATE_CONVERGENCE_THRESHOLD = _SPIRAL_PROBLEM_CANDIDATE_CONVERGENCE_THRESHOLD
_CASCADE_CORRELATION_NETWORK_CANDIDATE_PATIENCE = _SPIRAL_PROBLEM_CANDIDATE_PATIENCE
_CASCADE_CORRELATION_NETWORK_CANDIDATE_WEIGHT_SELECTION = _SPIRAL_PROBLEM_CANDIDATE_WEIGHT_SELECTION
_CASCADE_CORRELATION_NETWORK_RANDOM_MAX_VALUE = _PROJECT_RANDOM_MAX_VALUE
_CASCADE_CORRELATION_NETWORK_SEQUENCE_MAX_VALUE = _PROJECT_SEQUENCE_MAX_VALUE
_CASCADE_CORRELATION_NETWORK_RANDOM_SEED = _PROJECT_RANDOM_SEED
_CASCADE_CORRELATION_NETWORK_RANDOM_VALUE_SCALE = _SPIRAL_PROBLEM_RANDOM_VALUE_SCALE
_CASCADE_CORRELATION_NETWORK_HDF5_PROJECT_SNAPSHOTS_DIR = _HDF5_PROJECT_SNAPSHOTS_DIR
# _CASCADE_CORRELATION_NETWORK_BASE_MANAGER_AUTHKEY = _PROJECT_MODEL_AUTHKEY
_CASCADE_CORRELATION_NETWORK_AUTHKEY = _PROJECT_MODEL_AUTHKEY
# Use the full address tuple (IP, port) - port 0 means dynamic allocation
_CASCADE_CORRELATION_NETWORK_BASE_MANAGER_IP = _PROJECT_MODEL_BASE_MANAGER_ADDRESS_IP
_CASCADE_CORRELATION_NETWORK_BASE_MANAGER_PORT = _PROJECT_MODEL_BASE_MANAGER_ADDRESS_PORT
_CASCADE_CORRELATION_NETWORK_BASE_MANAGER_ADDRESS = _PROJECT_MODEL_BASE_MANAGER_ADDRESS
# _CASCADE_CORRELATION_NETWORK_BASE_MANAGER_TIMEOUT = _PROJECT_MODEL_BASE_MANAGER_TIMEOUT
_CASCADE_CORRELATION_NETWORK_TARGET_ACCURACY = _PROJECT_MODEL_TARGET_ACCURACY
_CASCADE_CORRELATION_NETWORK_STATUS_DISPLAY_FREQUENCY = _SPIRAL_PROBLEM_STATUS_DISPLAY_FREQUENCY
# _CASCADE_CORRELATION_NETWORK_CANDIDATE_TRAINING_SLEEPYTIME = _PROJECT_MODEL_CANDIDATE_TRAINING_SLEEPYTIME
_CASCADE_CORRELATION_NETWORK_SHUTDOWN_TIMEOUT = _PROJECT_MODEL_SHUTDOWN_TIMEOUT
_CASCADE_CORRELATION_NETWORK_TASK_QUEUE_TIMEOUT = _PROJECT_MODEL_TASK_QUEUE_TIMEOUT
_CASCADE_CORRELATION_NETWORK_WORKER_STANDBY_SLEEPYTIME = _PROJECT_MODEL_WORKER_STANDBY_SLEEPYTIME
_CASCADE_CORRELATION_NETWORK_CANDIDATE_TRAINING_CONTEXT = _PROJECT_CANDIDATE_TRAINING_CONTEXT
# PARALLEL-FIX (RC-1): Worker thread count constant for PyTorch thread pinning
_CASCADE_CORRELATION_NETWORK_WORKER_THREAD_COUNT = _PROJECT_MODEL_WORKER_THREAD_COUNT

# ISSUE-319 (defect #3): Remote candidate-result collection budget. The dual-path remote
# leg previously reused _CASCADE_CORRELATION_NETWORK_SHUTDOWN_TIMEOUT (~10s — a process
# *teardown* budget) to wait for a full candidate-training round (tens of seconds), so
# collect_results always timed out, every remote result was discarded as "late", the
# tasks were retried on the saturated local pool, and the network stalled at one hidden
# unit. These scale the collection wait to the training workload (candidate_epochs) with
# a floor and a hard ceiling. The ceiling, paired with the worker-liveness early-exit in
# WorkerCoordinator.collect_results, bounds the worst case (all remote workers die
# mid-round) so the round falls back to local retry promptly instead of blocking for the
# full budget. The wait returns as soon as all results arrive, so healthy rounds are
# unaffected — the budget is only an upper bound.
_CASCADE_CORRELATION_NETWORK_REMOTE_COLLECT_SECONDS_PER_EPOCH = 1.0
_CASCADE_CORRELATION_NETWORK_REMOTE_COLLECT_MIN_TIMEOUT = 120.0
_CASCADE_CORRELATION_NETWORK_REMOTE_COLLECT_MAX_TIMEOUT = 900.0


#####################################################################################################################################################################################################
# Define constants for the CascadeCorrelationNetwork class, logging Configuration
_CASCADE_CORRELATION_NETWORK_LOG_DATE_FORMAT = _SPIRAL_PROBLEM_LOG_DATE_FORMAT
_CASCADE_CORRELATION_NETWORK_LOG_FILE_NAME = _SPIRAL_PROBLEM_LOG_FILE_NAME
_CASCADE_CORRELATION_NETWORK_LOG_FILE_PATH = _SPIRAL_PROBLEM_LOG_FILE_PATH

_CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING = _SPIRAL_PROBLEM_LOG_FORMATTER_STRING
_CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING_CONSOLE = _SPIRAL_PROBLEM_LOG_FORMATTER_STRING_CONSOLE
_CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING_FILE = _SPIRAL_PROBLEM_LOG_FORMATTER_STRING_FILE


#####################################################################################################################################################################################################
# Define constants for the CascadeCorrelationNetwork class during logging initialization and configuration
#     NOTE:  To adjust log level for the CascadeCorrelationNetwork class during logging initialization and configuration, change the following line(s):
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_NAME_DEFAULT
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG = _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG

_CASCOR_CORRELATION_NETWORK_LOG_LEVEL_LOGGING_CONFIG = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_DICT[_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the default logging level for the CascadeCorrelationNetwork class
#     NOTE:  To adjust log level for the CascadeCorrelationNetwork class, change the following line(s):
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT
# _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _CASCOR_LOG_LEVEL_NAME
_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME = _SPIRAL_PROBLEM_LOG_LEVEL_NAME

_CASCADE_CORRELATION_NETWORK_LOG_LEVEL = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_DICT[_CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME]
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the CandidateUnit class, candidate_unit.py file
#####################################################################################################################################################################################################
_CANDIDATE_UNIT_ACTIVATION_FUNCTION = _CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION
_CANDIDATE_UNIT_ACTIVATION_FUNCTION_DEFAULT = _CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_DEFAULT
_CANDIDATE_UNIT_ACTIVATION_FUNCTION_NAME = _CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTION_NAME
_CANDIDATE_UNIT_ACTIVATION_FUNCTIONS_DICT = _CASCADE_CORRELATION_NETWORK_ACTIVATION_FUNCTIONS_DICT

# _CANDIDATE_UNIT_DISPLAY_FREQUENCY = _CASCADE_CORRELATION_NETWORK_DISPLAY_FREQUENCY
_CANDIDATE_UNIT_EPOCHS_MAX = _CASCADE_CORRELATION_NETWORK_EPOCHS_MAX
_CANDIDATE_UNIT_INPUT_SIZE = _CASCADE_CORRELATION_NETWORK_INPUT_SIZE
_CANDIDATE_UNIT_OUTPUT_SIZE = _CASCADE_CORRELATION_NETWORK_OUTPUT_SIZE
_CANDIDATE_UNIT_LEARNING_RATE = _CASCADE_CORRELATION_NETWORK_CANDIDATE_LEARNING_RATE
_CANDIDATE_UNIT_RANDOM_SEED = _CASCADE_CORRELATION_NETWORK_RANDOM_SEED
_CANDIDATE_UNIT_RANDOM_MAX_VALUE = _CASCADE_CORRELATION_NETWORK_RANDOM_MAX_VALUE
_CANDIDATE_UNIT_SEQUENCE_MAX_VALUE = _CASCADE_CORRELATION_NETWORK_SEQUENCE_MAX_VALUE
_CANDIDATE_UNIT_RANDOM_VALUE_SCALE = _CASCADE_CORRELATION_NETWORK_RANDOM_VALUE_SCALE
_CANDIDATE_UNIT_INITIAL_RESIDUAL_ERROR = _PROJECT_RESIDUAL_ERROR_DEFAULT

_CANDIDATE_UNIT_EARLY_STOPPING = _PROJECT_MODEL_CANDIDATE_EARLY_STOPPING
_CANDIDATE_UNIT_PATIENCE = _PROJECT_MODEL_CANDIDATE_PATIENCE
_CANDIDATE_UNIT_CONVERGENCE_THRESHOLD = _PROJECT_MODEL_CANDIDATE_CONVERGENCE_THRESHOLD
# A CandidateUnit not told which weights to keep keeps its last ones, as every unit did before the setting
# existed: a juniper-cascor-worker 0.7.0 builds its units without the setting from whatever
# juniper-cascor-model it has, so this default decides what such a worker returns. The setting's own default,
# "best", is the network's (_CASCADE_CORRELATION_NETWORK_CANDIDATE_WEIGHT_SELECTION), which passes it to every
# unit it builds (design note 2026-12-24 §11.6, W11).
_CANDIDATE_UNIT_WEIGHT_SELECTION = _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST
_CANDIDATE_UNIT_WEIGHT_SELECTION_OPTIONS = _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_OPTIONS
_CANDIDATE_UNIT_WEIGHT_SELECTION_LAST = _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST
_CANDIDATE_UNIT_DISPLAY_FREQUENCY = _PROJECT_MODEL_CANDIDATE_DISPLAY_FREQUENCY
_CANDIDATE_UNIT_STATUS_FREQUENCY = _PROJECT_MODEL_DISPLAY_FREQUENCY
_CANDIDATE_UNIT_POOL_SIZE = _PROJECT_MODEL_CANDIDATE_POOL_SIZE
_CANDIDATE_UNIT_EPOCHS = _PROJECT_MODEL_CANDIDATE_EPOCHS
_CANDIDATE_UNIT_LEARNING_RATE = _PROJECT_MODEL_CANDIDATE_UNIT_LEARNING_RATE


#####################################################################################################################################################################################################
# Define constants for the  CandidateUnit class Log Level data structures
_CANDIDATE_UNIT_LOG_LEVEL_CUSTOM_NAMES_LIST = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_CUSTOM_NAMES_LIST
_CANDIDATE_UNIT_LOG_LEVEL_METHODS_DICT = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_METHODS_DICT
_CANDIDATE_UNIT_LOG_LEVEL_METHODS_LIST = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_METHODS_LIST
_CANDIDATE_UNIT_LOG_LEVEL_NAMES_LIST = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAMES_LIST
_CANDIDATE_UNIT_LOG_LEVEL_NUMBERS_DICT = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_DICT
_CANDIDATE_UNIT_LOG_LEVEL_NUMBERS_LIST = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NUMBERS_LIST
_CANDIDATE_UNIT_LOG_LEVEL_REDEFINITION = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_REDEFINITION
_CANDIDATE_UNIT_LOG_MESSAGE_DEFAULT = _CASCADE_CORRELATION_NETWORK_LOG_MESSAGE_DEFAULT


#####################################################################################################################################################################################################
# Define constants for the CandidateUnit class, logging Configuration
_CANDIDATE_UNIT_LOG_DATE_FORMAT = _CASCADE_CORRELATION_NETWORK_LOG_DATE_FORMAT
_CANDIDATE_UNIT_LOG_FILE_NAME = _CASCADE_CORRELATION_NETWORK_LOG_FILE_NAME
_CANDIDATE_UNIT_LOG_FILE_PATH = _CASCADE_CORRELATION_NETWORK_LOG_FILE_PATH

_CANDIDATE_UNIT_LOG_FORMATTER_STRING = _CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING
_CANDIDATE_UNIT_LOG_FORMATTER_STRING_CONSOLE = _CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING_CONSOLE
_CANDIDATE_UNIT_LOG_FORMATTER_STRING_FILE = _CASCADE_CORRELATION_NETWORK_LOG_FORMATTER_STRING_FILE


#####################################################################################################################################################################################################
# Define the default logging level for the CandidateUnit class during logging configuration.
#     NOTE:  To adjust log level for the CandidateUnit class during logging configuration, change the following line(s):
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG
# _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG
_CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG

_CANDIDATE_UNIT_LOG_LEVEL_LOGGING_CONFIG = _CANDIDATE_UNIT_LOG_LEVEL_NUMBERS_DICT[_CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the default logging level for the CandidateUnit class
#     NOTE:  To adjust log level for the CandidateUnit class, change the following line(s):
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _CASCOR_LOG_LEVEL_NAME
# _CANDIDATE_UNIT_LOG_LEVEL_NAME = _SPIRAL_PROBLEM_LOG_LEVEL_NAME
_CANDIDATE_UNIT_LOG_LEVEL_NAME = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME

_CANDIDATE_UNIT_LOG_LEVEL = _CANDIDATE_UNIT_LOG_LEVEL_NUMBERS_DICT[_CANDIDATE_UNIT_LOG_LEVEL_NAME]
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the LogConfig class
#####################################################################################################################################################################################################
_LOG_CONFIG_LOG_ALLOW_LOG_LEVEL_REDEFINITION = _PROJECT_LOG_LEVEL_REDEFINITION
_LOG_CONFIG_LOG_CONFIG_FILE_NAME = _PROJECT_LOG_CONFIG_FILE_NAME
_LOG_CONFIG_LOG_CONFIG_FILE_PATH = _PROJECT_LOG_CONFIG_FILE_PATH
# Define custom logging level lists
_LOG_CONFIG_LOG_LEVEL_CUSTOM_NAMES_LIST = _PROJECT_LOG_LEVEL_CUSTOM_NAMES_LIST
# Define list and dict data structures for all logging levels
_LOG_CONFIG_LOG_LEVEL_METHODS_DICT = _PROJECT_LOG_LEVEL_METHODS_DICT
_LOG_CONFIG_LOG_LEVEL_METHODS_LIST = _PROJECT_LOG_LEVEL_METHODS_LIST
_LOG_CONFIG_LOG_LEVEL_NAMES_LIST = _PROJECT_LOG_LEVEL_NAMES_LIST
_LOG_CONFIG_LOG_LEVEL_NUMBERS_DICT = _PROJECT_LOG_LEVEL_NUMBERS_DICT
_LOG_CONFIG_LOG_LEVEL_NUMBERS_LIST = _PROJECT_LOG_LEVEL_NUMBERS_LIST
_LOG_CONFIG_LOG_LEVEL_REDEFINITION = _PROJECT_LOG_LEVEL_REDEFINITION
_LOG_CONFIG_LOG_MESSAGE_DEFAULT = _PROJECT_LOG_MESSAGE_DEFAULT


#####################################################################################################################################################################################################
# Define constants for the LogConfig class, logging configuration
_LOG_CONFIG_LOG_DATE_FORMAT = _PROJECT_LOG_DATE_FORMAT
_LOG_CONFIG_LOG_FILE_NAME = _PROJECT_LOG_FILE_NAME
_LOG_CONFIG_LOG_FILE_PATH = _PROJECT_LOG_FILE_PATH

_LOG_CONFIG_LOG_FORMATTER_STRING = _CASCOR_LOG_FORMATTER_STRING
_LOG_CONFIG_LOG_FORMATTER_STRING_CONSOLE = _CASCOR_LOG_FORMATTER_STRING_CONSOLE
_LOG_CONFIG_LOG_FORMATTER_STRING_FILE = _CASCOR_LOG_FORMATTER_STRING_FILE


#####################################################################################################################################################################################################
# Define the default logging level for the LogConfig class during logging configuration.
#     NOTE:  To adjust log level for the LogConfig class during logging configuration, change the following line(s):
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT
_LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG = _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG

_LOG_CONFIG_LOG_LEVEL_LOGGING_CONFIG = _LOG_CONFIG_LOG_LEVEL_NUMBERS_DICT[_LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the default logging level for the LogConfig class
#     NOTE: To adjust log level for the LogConfig class, change the following line(s):
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
# _LOG_CONFIG_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT
_LOG_CONFIG_LOG_LEVEL_NAME = _CASCOR_LOG_LEVEL_NAME
# _LOG_CONFIG_LOG_LEVEL_NAME = _SPIRAL_PROBLEM_LOG_LEVEL_NAME
# _LOG_CONFIG_LOG_LEVEL_NAME = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME
# _LOG_CONFIG_LOG_LEVEL_NAME = _CANDIDATE_UNIT_LOG_LEVEL_NAME

_LOG_CONFIG_LOG_LEVEL = _LOG_CONFIG_LOG_LEVEL_NUMBERS_DICT[_LOG_CONFIG_LOG_LEVEL_NAME]
#####################################################################################################################################################################################################


#####################################################################################################################################################################################################
# Define constants for the Logger class
#####################################################################################################################################################################################################
_LOGGER_LOG_ALLOW_LOG_LEVEL_REDEFINITION = _LOG_CONFIG_LOG_ALLOW_LOG_LEVEL_REDEFINITION
_LOGGER_LOG_CONFIG_FILE_NAME = _LOG_CONFIG_LOG_CONFIG_FILE_NAME
_LOGGER_LOG_CONFIG_FILE_PATH = _LOG_CONFIG_LOG_CONFIG_FILE_PATH
_LOGGER_LOG_LEVEL_CUSTOM_NAMES_LIST = _LOG_CONFIG_LOG_LEVEL_CUSTOM_NAMES_LIST
_LOGGER_LOG_LEVEL_LOGGING_CONFIG = _LOG_CONFIG_LOG_LEVEL_LOGGING_CONFIG
_LOGGER_LOG_LEVEL_METHODS_DICT = _LOG_CONFIG_LOG_LEVEL_METHODS_DICT
_LOGGER_LOG_LEVEL_METHODS_LIST = _LOG_CONFIG_LOG_LEVEL_METHODS_LIST
_LOGGER_LOG_LEVEL_NAMES_LIST = _LOG_CONFIG_LOG_LEVEL_NAMES_LIST
_LOGGER_LOG_LEVEL_NUMBERS_DICT = _LOG_CONFIG_LOG_LEVEL_NUMBERS_DICT
_LOGGER_LOG_LEVEL_NUMBERS_LIST = _LOG_CONFIG_LOG_LEVEL_NUMBERS_LIST
_LOGGER_LOG_LEVEL_REDEFINITION = _LOG_CONFIG_LOG_LEVEL_REDEFINITION
_LOGGER_LOG_MESSAGE_DEFAULT = _LOG_CONFIG_LOG_MESSAGE_DEFAULT


#####################################################################################################################################################################################################
# Define constants for the Logger class, logging configuration
_LOGGER_LOG_LOGGING_CONFIGURED_DEFAULT = _PROJECT_LOG_LOGGING_CONFIGURED_DEFAULT
_LOGGER_LOG_DATE_FORMAT = _LOG_CONFIG_LOG_DATE_FORMAT
_LOGGER_LOG_FILE_NAME = _LOG_CONFIG_LOG_FILE_NAME
_LOGGER_LOG_FILE_PATH = _LOG_CONFIG_LOG_FILE_PATH
# PLAN PR 2.1 (LR-31, LR-32): the class Logger's application constants, the lowest layers it resolves when a value is
# used. Neither carries an environment override, unlike _LOGGER_LOG_FILE_PATH and _LOGGER_LOG_LEVEL_NAME, which are read
# at import for the constructors that still take them as defaults.
_LOGGER_LOG_DIR_CONSTANT = _PROJECT_LOG_DIR_CONSTANT
_LOGGER_LOG_LEVEL_NAME_CONSTANT = _PROJECT_LOG_LEVEL_NAME_INFO

_LOGGER_LOG_FORMATTER_STRING = _LOG_CONFIG_LOG_FORMATTER_STRING
_LOGGER_LOG_FORMATTER_STRING_CONSOLE = _PROJECT_LOG_FORMATTER_STRING_CONSOLE
_LOGGER_LOG_FORMATTER_STRING_FILE = _PROJECT_LOG_FORMATTER_STRING_FILE
# _LOGGER_NAME = _PROJECT_LOGGER_NAME


#####################################################################################################################################################################################################
# Define the default logging level for the Logger class during logging configuration
#     NOTE: To adjust log level for the Logger class during logging configuration, change the following line(s):
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_ERROR
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_WARNING
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_INFO
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEBUG
#
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _PROJECT_LOG_LEVEL_NAME_DEFAULT
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCOR_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _SPIRAL_PROBLEM_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME_LOGGING_CONFIG
# _LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _CANDIDATE_UNIT_LOG_LEVEL_NAME_LOGGING_CONFIG
_LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG = _LOG_CONFIG_LOG_LEVEL_NAME_LOGGING_CONFIG

_LOGGER_LOG_LEVEL_LOGGING_CONFIG = _LOGGER_LOG_LEVEL_NUMBERS_DICT[_LOGGER_LOG_LEVEL_NAME_LOGGING_CONFIG]


#####################################################################################################################################################################################################
# Define the default logging level for the Logger class.
#     NOTE: To adjust log level for the Logger class, change the following line(s):
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_FATAL
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_CRITICAL
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_ERROR
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_WARNING
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_INFO
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEBUG
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_VERBOSE
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_TRACE
#
# _LOGGER_LOG_LEVEL_NAME = _PROJECT_LOG_LEVEL_NAME_DEFAULT
# _LOGGER_LOG_LEVEL_NAME = _CASCOR_LOG_LEVEL_NAME
# _LOGGER_LOG_LEVEL_NAME = _SPIRAL_PROBLEM_LOG_LEVEL_NAME
# _LOGGER_LOG_LEVEL_NAME = _CASCADE_CORRELATION_NETWORK_LOG_LEVEL_NAME
# _LOGGER_LOG_LEVEL_NAME = _CANDIDATE_UNIT_LOG_LEVEL_NAME
_LOGGER_LOG_LEVEL_NAME = _LOG_CONFIG_LOG_LEVEL_NAME

_LOGGER_LOG_LEVEL = _LOGGER_LOG_LEVEL_NUMBERS_DICT[_LOGGER_LOG_LEVEL_NAME]
#####################################################################################################################################################################################################
