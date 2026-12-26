"""Network API request/response models."""

from typing import Literal

from pydantic import BaseModel, Field

from cascor_constants.constants_api import (
    _PROJECT_API_NETWORK_ACTIVATION_FUNCTION_DEFAULT,
    _PROJECT_API_NETWORK_CANDIDATE_EPOCHS_DEFAULT,
    _PROJECT_API_NETWORK_CANDIDATE_LEARNING_RATE_DEFAULT,
    _PROJECT_API_NETWORK_CANDIDATE_POOL_SIZE_DEFAULT,
    _PROJECT_API_NETWORK_CORRELATION_THRESHOLD_DEFAULT,
    _PROJECT_API_NETWORK_INIT_OUTPUT_WEIGHTS_DEFAULT,
    _PROJECT_API_NETWORK_INPUT_SIZE_DEFAULT,
    _PROJECT_API_NETWORK_LEARNING_RATE_DEFAULT,
    _PROJECT_API_NETWORK_MAX_HIDDEN_UNITS_DEFAULT,
    _PROJECT_API_NETWORK_MAX_ITERATIONS_DEFAULT,
    _PROJECT_API_NETWORK_OUTPUT_EPOCHS_DEFAULT,
    _PROJECT_API_NETWORK_OUTPUT_SIZE_DEFAULT,
    _PROJECT_API_NETWORK_PATIENCE_DEFAULT,
)
from cascor_constants.constants_candidates.constants_candidates import _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION


class NetworkCreateRequest(BaseModel):
    """Request to create a new CasCor network."""

    input_size: int = Field(_PROJECT_API_NETWORK_INPUT_SIZE_DEFAULT, ge=1, description="Number of input features")
    output_size: int = Field(_PROJECT_API_NETWORK_OUTPUT_SIZE_DEFAULT, ge=1, description="Number of output classes")
    learning_rate: float = Field(_PROJECT_API_NETWORK_LEARNING_RATE_DEFAULT, gt=0, description="Learning rate")
    candidate_learning_rate: float = Field(_PROJECT_API_NETWORK_CANDIDATE_LEARNING_RATE_DEFAULT, gt=0)
    max_hidden_units: int = Field(_PROJECT_API_NETWORK_MAX_HIDDEN_UNITS_DEFAULT, ge=1)
    candidate_pool_size: int = Field(_PROJECT_API_NETWORK_CANDIDATE_POOL_SIZE_DEFAULT, ge=1)
    correlation_threshold: float = Field(_PROJECT_API_NETWORK_CORRELATION_THRESHOLD_DEFAULT, ge=0)
    patience: int = Field(_PROJECT_API_NETWORK_PATIENCE_DEFAULT, ge=1)
    candidate_epochs: int = Field(_PROJECT_API_NETWORK_CANDIDATE_EPOCHS_DEFAULT, ge=1)
    output_epochs: int = Field(_PROJECT_API_NETWORK_OUTPUT_EPOCHS_DEFAULT, ge=1)
    # C2b / Q1 outcome (c): ``epochs_max`` left the create surface — the engine
    # never read the attribute (it gated nothing), and the value is now derived
    # per run from the granular limits (see TrainingLifecycleManager.derive_epochs_cap).
    # Bodies that still send the key are ignored by pydantic's default
    # extra-handling; the schema no longer advertises it.
    max_iterations: int = Field(_PROJECT_API_NETWORK_MAX_ITERATIONS_DEFAULT, ge=1, description="Maximum cascade growth iterations")
    init_output_weights: Literal["zero", "random"] = Field(_PROJECT_API_NETWORK_INIT_OUTPUT_WEIGHTS_DEFAULT, description="Initialization mode for new hidden unit output weights")
    # CAN-010 / ENH-006 (Phase 6E Sprint A-2): output-layer optimizer.
    # The full registry lives in ``cascade_correlation.py::_create_optimizer``
    # — duplicating it as a Literal here keeps the API surface explicit and
    # gives clients a 422 instead of a runtime warning when they ask for an
    # unsupported optimizer.
    optimizer_type: Literal[
        "Adam",
        "AdamW",
        "SGD",
        "RMSprop",
        "NAdam",
        "RAdam",
        "Adamax",
        "Adagrad",
        "Adadelta",
        "Adafactor",
        "ASGD",
        "LBFGS",
        "Rprop",
        "Muon",
    ] = Field("Adam", description="Output-layer optimizer (defaults to Adam)")
    # CAN-011 (Phase 6E Sprint A-3): output-layer activation function.
    # Mirrors ``_PROJECT_MODEL_ACTIVATION_FUNCTIONS_NAME_LIST`` in
    # ``constants_activation.py`` (the source of truth for the supported
    # registry); duplicating it as a Literal here returns a 422 on
    # unsupported names rather than letting the network silently fall back
    # to the default at ``_init_activation_function`` time.
    activation_function_name: Literal[
        "Identity",
        "Tanh",
        "Sigmoid",
        "ReLU",
        "LeakyReLU",
        "ELU",
        "SELU",
        "GELU",
        "Softmax",
        "Softplus",
        "Hardtanh",
        "Softshrink",
        "Tanhshrink",
        "tanh",
        "sigmoid",
        "relu",
    ] = Field(_PROJECT_API_NETWORK_ACTIVATION_FUNCTION_DEFAULT, description="Hidden-unit activation function (defaults to Tanh)")
    # Which weights a trained candidate keeps (juniper-cascor design note 2026-12-24 §11); "best" is the default, "last"
    # reproduces results from before the setting existed. The values repeat
    # _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_OPTIONS, and a test holds them equal; the default is that one constant.
    candidate_weight_selection: Literal["last", "best"] = Field(_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION, description="Which weights a trained candidate keeps: 'best' (its epoch of highest correlation, the default) or 'last' (as training left them, the behavior before this setting)")


class NetworkInfo(BaseModel):
    """Network information response."""

    input_size: int
    output_size: int
    hidden_units: int
    max_hidden_units: int
    learning_rate: float
    uuid: str = ""


# ---------------------------------------------------------------------
# CAN-015h-1: PATCH /v1/network/weights request body
# ---------------------------------------------------------------------


class PatchWeightsRequest(BaseModel):
    """Body for ``PATCH /v1/network/weights`` (CAN-015h-1).

    Targets one of the network's mutable parameter groups:

    - ``target="output"``: rewrites the entire output-layer
      ``weights`` matrix or ``bias`` vector. ``hidden_unit_index``
      must be ``None``.
    - ``target="hidden_unit"``: rewrites a specific hidden unit's
      ``weights`` vector or ``bias`` scalar.
      ``hidden_unit_index`` is required and must be a valid index
      into the current ``hidden_units`` list.

    The caller must include the **exact** shape — partial updates
    are rejected with 400 (see lifecycle's ``patch_weights``).
    Rationale per the design plan: forces the canopy UI to be
    explicit and prevents subtle off-by-one bugs in the wire
    layer. NaN/Inf values are rejected with 422.

    Plan: ``notes/PHASE_6E_DEFERRED_CAN-015GH_DESIGN.md`` §"Endpoint
    design / 1. PATCH /v1/network/weights" (juniper-ml).
    """

    target: Literal["output", "hidden_unit"] = Field(description="Which parameter group to patch")
    field: Literal["weights", "bias"] = Field(description="Which field on the target to patch")
    values: list = Field(description="New values, shape must match target exactly")
    hidden_unit_index: int | None = Field(default=None, ge=0, description="Required iff target == 'hidden_unit'")
    dtype: Literal["float32", "float64"] = Field(default="float32", description="Source dtype; cast to float32 internally")


# ---------------------------------------------------------------------
# CAN-015h-2: POST /v1/network/hidden-units request body
# ---------------------------------------------------------------------


class AddHiddenUnitRequest(BaseModel):
    """Body for ``POST /v1/network/hidden-units`` (CAN-015h-2).

    Append a fresh hidden unit at the cascade tail. The new unit's
    output-layer column is initialized to zero, so it contributes
    nothing to predictions until the user re-trains or patches the
    output layer (see h-1 → ``PATCH /v1/network/weights``).

    V1 limits:

    - ``position`` is **tail-only**. Insert-at-position is documented
      in the design plan but deferred from V1 because the
      connectivity-rewrite semantics are user-surprising and worth
      shipping with explicit UI text. A future PR will add
      ``position: int`` once that text exists.

    Plan: ``notes/PHASE_6E_DEFERRED_CAN-015GH_DESIGN.md`` §"Endpoint
    design / 2. POST /v1/network/hidden-units" (juniper-ml).
    """

    weights: list = Field(description="Weight vector, shape [input_size + num_existing_hidden_units]")
    bias: float = Field(default=0.0, description="Bias scalar")
    activation: Literal[
        "Identity",
        "Tanh",
        "Sigmoid",
        "ReLU",
        "LeakyReLU",
        "ELU",
        "SELU",
        "GELU",
        "Softmax",
        "Softplus",
        "Hardtanh",
        "Softshrink",
        "Tanhshrink",
        "tanh",
        "sigmoid",
        "relu",
    ] = Field(default="Tanh", description="Activation function name (mirrors the network-create registry)")
    position: Literal["tail"] = Field(default="tail", description="V1 supports tail-only; insert-at-position deferred")
