# Juniper Cascor - Source Code Manual

**Version**: 0.3.22  
**Last Updated**: 2026-10-08  
**Purpose**: Comprehensive guide for understanding and modifying the source code

---

## Table of Contents

1. [Module-by-Module Overview](#module-by-module-overview)
2. [Code Architecture](#code-architecture)
3. [Extension Points](#extension-points)
4. [Coding Conventions](#coding-conventions)

---

## Module-by-Module Overview

### cascade_correlation/

**Location**: `src/cascade_correlation/`  
**Purpose**: Core neural network implementation

```
cascade_correlation/
├── cascade_correlation.py              # Main CascadeCorrelationNetwork class
├── cascade_correlation_config/
│   └── cascade_correlation_config.py   # CascadeCorrelationConfig, OptimizerConfig
└── cascade_correlation_exceptions/
    └── cascade_correlation_exceptions.py  # Custom exceptions
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `CascadeCorrelationNetwork` | Main network class with fit(), forward(), save/load |
| `CascadeCorrelationConfig` | Configuration dataclass |
| `OptimizerConfig` | Optimizer settings |
| `TrainingResults` | Training result dataclass |

**Core Logic**:

1. **Training Loop** (`fit()`):
   - Train output layer until convergence or patience exceeded
   - If target accuracy not reached, train candidate pool
   - Select best candidate(s) and add to network
   - Repeat until target accuracy or max hidden units
   - Early-stopping behavior depends on data availability:
     - With `x_val`/`y_val`: patience is evaluated against validation loss.
     - Without validation data: patience is evaluated against training loss using the same convergence threshold.

2. **Network Growth** (`_add_hidden_unit()`):
   - Freeze existing hidden units
   - Connect new unit to all inputs and existing hidden units
   - Expand output layer to include new unit output

3. **Validation** (`_validate_training_inputs()`):
   - Check tensor validity (not None, correct shape)
   - Validate NaN/Inf values
   - Check batch sizes match

### candidate_unit/

**Location**: `src/candidate_unit/`  
**Purpose**: Candidate hidden unit for network growth

```
candidate_unit/
└── candidate_unit.py   # CandidateUnit class
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `CandidateUnit` | Single candidate with weights/bias |
| `CandidateTrainingResult` | Training result dataclass |
| `CandidateCorrelationCalculation` | Correlation calculation result |

**Core Logic**:

1. **Correlation Optimization**:
   - Compute Pearson correlation between unit output and residual error
   - Use gradient descent to maximize absolute correlation
   - Track best correlation across all output dimensions

2. **Weight Updates**:

   ```python
   # Gradient ascent on correlation (sign determines direction)
   gradient = compute_correlation_gradient(output, residual_error)
   weights += learning_rate * sign(correlation) * gradient
   ```

### spiral_problem/

**Location**: `src/spiral_problem/`  
**Purpose**: Classic two-spiral classification benchmark

```
spiral_problem/
└── spiral_problem.py   # SpiralProblem class
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `SpiralProblem` | Problem evaluator (uses JuniperDataClient for data) |

**Note**: Data generation has been moved to the JuniperData service. `SpiralProblem` now uses `JuniperDataClient` to fetch datasets from the external service rather than generating data locally.

**Usage Pattern**:

```python
sp = SpiralProblem()
results = sp.evaluate(
    n_points=100,    # Points per spiral
    n_spirals=2,     # Number of spirals
    noise=0.1,       # Noise level
    epochs=100,      # Training epochs
    plot=True        # Enable visualization
)
```

### juniper_data_client/

**Location**: `src/juniper_data_client/`  
**Purpose**: REST API client for JuniperData service

```
juniper_data_client/
├── __init__.py
└── client.py   # JuniperDataClient class
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `JuniperDataClient` | HTTP client for JuniperData API |

**API Methods**:

- `create_dataset()` - Request dataset generation
- `download_artifact_npz()` - Download generated dataset as NPZ

### snapshots/

**Location**: `src/snapshots/`  
**Purpose**: HDF5 serialization system

```
snapshots/
├── snapshot_serializer.py  # CascadeHDF5Serializer
├── snapshot_utils.py       # HDF5Utils helper functions
├── snapshot_cli.py         # Command-line interface
└── snapshot_common.py      # Common serialization helpers
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `CascadeHDF5Serializer` | Main serialization class |
| `HDF5Utils` | Utility functions (list, verify, cleanup) |
| CLI | Command-line tools for snapshot management |

**Serialization Flow**:

```
Network → save_to_hdf5()
    ↓
CascadeHDF5Serializer._save_network()
    ↓
Create HDF5 groups: /metadata, /architecture, /weights, /training_state, /random_state
    ↓
Compress and write to file
```

### cascor_constants/

**Location**: `src/cascor_constants/`  
**Purpose**: All project constants organized by domain

```
cascor_constants/
├── constants.py                  # Main constants aggregator
├── constants_activation/
│   └── constants_activation.py   # Activation function constants
├── constants_candidates/
│   └── constants_candidates.py   # Candidate training constants
├── constants_hdf5/
│   └── constants_hdf5.py         # Serialization constants
├── constants_logging/
│   └── constants_logging.py      # Logging constants
├── constants_model/
│   └── constants_model.py        # Model architecture constants
└── constants_problem/
    └── constants_problem.py      # Problem-specific constants
```

**Usage Pattern**:

```python
from cascor_constants.constants import (
    _CASCOR_LOG_LEVEL_NAME,
    _DEFAULT_LEARNING_RATE,
    _DEFAULT_CANDIDATE_POOL_SIZE,
)
```

**Important Note**: Constants are prefixed with underscore to indicate they are module-private. Use configuration objects to override defaults.

### log_config/

**Location**: `src/log_config/`  
**Purpose**: Custom logging infrastructure

```
log_config/
├── log_config.py     # LogConfig class
└── logger/
    └── logger.py     # Custom Logger class
```

**Key Features**:

- Extended log levels: TRACE (1), VERBOSE (5), STATUS (22), AUDIT (25), FATAL (60)
- Configurable via YAML or code
- Settings resolve through eight layers, setters above `JUNIPER_CASCOR_LOG_<PARAM>` above `JUNIPER_LOG_<PARAM>` above the YAML above the constants; mode is `12factor` (stdout only) under systemd, Kubernetes or a container and `custom` (console plus `juniper_cascor.<pid>.log`) elsewhere. See `REFERENCE.md` § Logging settings and their precedence
- A second, byte-gated copy ships in the `juniper-cascor-model` package
- Performance logging helpers

**Usage**:

```python
from log_config.logger.logger import Logger

Logger.trace("Detailed trace")
Logger.verbose("Verbose output")
Logger.info("Information")
Logger.warning("Warning")
```

### profiling/

**Location**: `src/profiling/`  
**Purpose**: Profiling infrastructure (added in 0.3.20)

```
profiling/
├── __init__.py
├── profiling.py         # ProfileContext, MemoryTracker
└── logging_utils.py     # SampledLogger, BatchLogger
```

**Key Components**:

| Component | Description |
|-----------|-------------|
| `ProfileContext` | cProfile context manager |
| `MemoryTracker` | tracemalloc context manager |
| `profile_function` | Decorator for function profiling |
| `memory_profile` | Decorator for memory profiling |
| `SampledLogger` | Log sampling for hot paths |
| `BatchLogger` | Batch log messages |

**CLI Flags** (in main.py):

- `--profile`: Enable cProfile
- `--profile-memory`: Enable tracemalloc
- `--profile-output`: Custom output directory
- `--profile-top-n`: Number of top items to show

### parallelism/blas_threads.py

**Location**: `src/parallelism/blas_threads.py`  
**Purpose**: Process-wide BLAS thread width, applied once at process start

`configure_blas_threads()` is called at the top of `src/main.py` and inside `src/api/__init__.py`, before either entry point imports numpy or torch. `api.app` imports torch at module level, so the service call has to stay in the package `__init__`. A call added later, in `api.app` or `server.py`, runs after that import and does not resize the pool already loaded in the parent.

Do not assign `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, or `OPENBLAS_NUM_THREADS` in any other module. `test_no_entry_point_hardcodes_blas_thread_vars` fails when another file under `src/` (outside `tests/` and `backups/`) does. The `torch.set_num_threads` pins in `cascade_correlation.py` (one per candidate worker, one on the parent) are a separate control and stay where they are.

Operator contract — default width 2, opt-out, and `setdefault`: [BLAS thread width](../install/REFERENCE.md#blas-thread-width).

### remote_client/

**Location**: `src/remote_client/`  
**Purpose**: Remote multiprocessing client for distributed training

```
remote_client/
└── remote_worker_client.py   # RemoteWorkerClient class
```

**Current Status**: Implemented but experimental. Used for distributing candidate training across multiple machines.

**Key Methods**:

```python
client = RemoteWorkerClient()
client.connect(address, authkey)
client.start_workers(num_workers)
client.stop_workers(timeout)
client.disconnect()
```

### api/websocket/ (ASGI transport)

**Location**: `src/api/websocket/`  
**Purpose**: Real-time training, control, and remote-worker channels

```
api/websocket/
├── manager.py           # WebSocketManager, ws_authenticate, admission
├── training_stream.py   # /ws/training metrics + resume + heartbeat
├── control_stream.py    # /ws/control commands + heartbeat
└── messages.py          # JSON frame builders
```

**Transport stack (important for dependency reviews):**

| Layer | What cascor uses |
|-------|------------------|
| Handlers | FastAPI / Starlette `WebSocket` only — **no** `import websockets` in `src/` |
| Server process | `uvicorn.run(...)` from `src/server.py` |
| Wire library | `websockets`, installed by `uvicorn[standard]` (`requirements.lock`: `# via uvicorn`) |

Do not add direct `websockets` calls in handlers.
Reserved close codes such as `1006` are rejected by the production `websockets` server; heartbeat timeouts use `1011` (documented in the API reference C3 contract).
A lock regen can move the `websockets` pin even when Dependabot's table omits it ([#701](https://github.com/pcalnon/juniper-cascor/pull/701): both locks `17.2`, conf freezes stayed `17.1`).
When that pin moves, prefer the WebSocket unit/integration suites listed under [ASGI WebSocket transport](../api/JUNIPER_CASCOR_API_REFERENCE.md#asgi-websocket-transport).

Heartbeat and control-idle timeouts on `training_stream.py` / `control_stream.py` are read through the module-local `_numeric_setting(obj, name, fallback)` helper before they reach `asyncio.sleep` / `asyncio.wait_for`, so a missing / non-numeric / `MagicMock` `app.state.settings` attribute falls back (`30` / `10` / `Settings.ws_control_idle_timeout_sec`) instead of raising `TypeError` and tearing down the loop.

### api/middleware.py (request body limits)

**Location**: `src/api/middleware.py`
**Purpose**: HTTP security middleware — body size cap, security headers, API-key / rate-limit gate

```
api/
├── middleware.py            # RequestBodyLimitMiddleware, SecurityHeadersMiddleware, SecurityMiddleware
├── security.py              # APIKeyAuth, RateLimiter
└── app.py                   # Registers middleware (LIFO)
```

**RequestBodyLimitMiddleware (CR-024):**

- Cap: `_PROJECT_API_MAX_REQUEST_BODY_BYTES` (10 MiB) from `cascor_constants.constants_api`
- Applies to `POST` / `PUT` / `PATCH` only
- A declared `Content-Length` over the cap → immediate **413**; an invalid header → **400**
- Always stream-reads mutating bodies with a cumulative byte cap — do **not** gate on `content_length is None` (that reopens the under-declared bypass)
- Caches under-limit bodies on `request._body` for downstream handlers (BUG-CC-15)
- WebSocket upgrades skip `BaseHTTPMiddleware` entirely

Regression tests: `src/tests/unit/api/test_api_middleware.py::TestRequestBodyLimitMiddleware`.
Operator reference: [Request body limits (CR-024)](../api/JUNIPER_CASCOR_API_REFERENCE.md#request-body-limits-cr-024).

### utils/

**Location**: `src/utils/`  
**Purpose**: General utility functions

```
utils/
└── utils.py   # Helper functions
```

**Key Functions**:

| Function | Description |
|----------|-------------|
| `display_progress(freq)` | Create progress display callback |
| `get_class_distribution(y)` | Get class counts from one-hot |
| `convert_to_numpy(x, y)` | Convert tensors to arrays |
| `convert_to_tensor(x, y)` | Convert arrays to tensors |

---

## Code Architecture

### Module Interaction Diagram

```
                        ┌─────────────────────────────────────┐
                        │         JuniperData Service         │
                        │        (External REST API)          │
                        └─────────────────────────────────────┘
                                          ▲
                                          │ HTTP
                                          │
┌─────────────────────────────────────────────────────────────────┐
│                           main.py                                │
│                    (Entry point, CLI args)                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      spiral_problem/                             │
│              (Problem definition & evaluation)                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            juniper_data_client/                           │  │
│  │         (JuniperDataClient - API client)                  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    cascade_correlation/                          │
│                (CascadeCorrelationNetwork)                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ fit() → train_output_layer() → train_candidates()        │  │
│  │         → _select_best_candidates() → _add_hidden_unit() │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ candidate_unit/ │  │   snapshots/    │  │  log_config/    │
│ (CandidateUnit) │  │ (Serialization) │  │   (Logging)     │
└─────────────────┘  └─────────────────┘  └─────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                     cascor_constants/                            │
│                 (Configuration defaults)                         │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow During Training

```
┌─────────────────────────────────────┐
│     JuniperData Service             │
│   (External dataset generation)     │
└─────────────────────────────────────┘
       │
       │ HTTP (create_dataset, download_artifact_npz)
       ▼
┌─────────────────────────────────────┐
│     JuniperDataClient               │
│   (REST API client)                 │
└─────────────────────────────────────┘
       │
       ▼
Input Data (x, y)
       │
       ▼
┌─────────────────────────────────────┐
│       Validate Inputs               │
│  (shape, type, NaN/Inf checks)      │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│    Train Output Layer               │
│  (gradient descent on MSE loss)     │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│   Check Stopping Criteria           │
│  (accuracy, patience, max epochs)   │
└─────────────────────────────────────┘
       │ (if not converged)
       ▼
┌─────────────────────────────────────┐
│  Calculate Residual Error           │
│  (target - output)                  │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│   Train Candidate Pool              │
│  (parallel or sequential)           │
│                                     │
│  ┌─────────────────────────────┐   │
│  │ Candidate 1: maximize corr  │   │
│  │ Candidate 2: maximize corr  │   │
│  │ ...                         │   │
│  │ Candidate N: maximize corr  │   │
│  └─────────────────────────────┘   │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│   Select Best Candidate(s)          │
│  (by absolute correlation)          │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│   Add to Network                    │
│  (freeze weights, expand output)    │
└─────────────────────────────────────┘
       │
       ▼
    Repeat (back to Train Output Layer)
```

### Dependency Flow

```python
# Import order shows dependency hierarchy
from cascor_constants.constants import ...        # No dependencies
from log_config.logger.logger import Logger       # Depends on constants
from cascade_correlation_config import ...        # Depends on constants
from candidate_unit import CandidateUnit          # Depends on config, logger
from cascade_correlation import ...               # Depends on all above
from spiral_problem import SpiralProblem          # Depends on network
from snapshots import ...                         # Depends on network
```

---

## Extension Points

### Adding New Problems

Create a new problem class following the `SpiralProblem` pattern:

```python
# src/my_problem/my_problem.py

from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig

class MyProblem:
    """Custom classification problem."""

    def __init__(self, **kwargs):
        self.config_params = kwargs

    def generate_dataset(self, n_samples):
        """Generate training data."""
        # Return (x, y) tensors
        x = ...  # shape: (n_samples, input_features)
        y = ...  # shape: (n_samples, n_classes) one-hot
        return x, y

    def evaluate(self, n_samples=100, epochs=100, **kwargs):
        """Run complete evaluation."""
        x, y = self.generate_dataset(n_samples)

        config = CascadeCorrelationConfig(
            input_size=x.shape[1],
            output_size=y.shape[1],
            **kwargs
        )
        network = CascadeCorrelationNetwork(config=config)

        history = network.fit(x, y, epochs=epochs)
        accuracy = network.get_accuracy(x, y)

        return {
            'accuracy': accuracy,
            'history': history,
            'network': network,
        }
```

### Adding New Activation Functions

1. Define the activation function:

```python
# src/cascor_constants/constants_activation/constants_activation.py

import torch

def custom_activation(x):
    """Custom activation function."""
    return torch.sigmoid(x) * 2 - 1  # Example: scaled sigmoid

# Add to activation dictionary
ACTIVATION_FUNCTIONS = {
    'tanh': torch.tanh,
    'sigmoid': torch.sigmoid,
    'relu': torch.relu,
    'custom': custom_activation,
}
```

2. Use in configuration:

```python
from cascor_constants.constants_activation.constants_activation import ACTIVATION_FUNCTIONS

config = CascadeCorrelationConfig(
    activation_function=ACTIVATION_FUNCTIONS['custom']
)
```

3. Ensure multiprocessing/pickle round-trip support:

```python
# src/utils/activation.py
from utils.activation import ActivationWithDerivative

ActivationWithDerivative.ACTIVATION_MAP.update(
    {
        "custom": custom_activation,         # functional form
        "CustomActivation": CustomActivation(),  # module/class form (if used)
    }
)
```

4. Add/extend activation pickling tests:

- Update `src/tests/unit/test_activation_with_derivative.py`.
- Add a round-trip assertion (`pickle.dumps` -> `pickle.loads`) for every new activation name you add.

**Important constraints**:

- `CandidateUnit` and `CascadeCorrelationNetwork` both call `ActivationWithDerivative(...)` during initialization, so unsupported names fail at deserialization time in worker paths.
- Unknown activation names raise `ValueError` during `__setstate__`; there is no silent fallback activation.
- Module activations used in this codebase include both lowercase and class-style keys where applicable (for example `identity`/`Identity` and `softmax`/`Softmax`).

### Adding New Serialization Formats

1. Create a new serializer class:

```python
# src/snapshots/json_serializer.py

import json
import torch

class CascadeJSONSerializer:
    """JSON serialization for network state."""

    @staticmethod
    def save(network, filepath):
        """Save network to JSON."""
        state = {
            'config': network.config.__dict__,
            'hidden_units': len(network.hidden_units),
            'weights': {
                'output': network.output_weights.tolist(),
                # ... more weights
            },
        }
        with open(filepath, 'w') as f:
            json.dump(state, f)

    @staticmethod
    def load(filepath):
        """Load network from JSON."""
        with open(filepath, 'r') as f:
            state = json.load(f)
        # Reconstruct network
        ...
```

2. Add methods to network class:

```python
def save_to_json(self, filepath):
    CascadeJSONSerializer.save(self, filepath)

@classmethod
def load_from_json(cls, filepath):
    return CascadeJSONSerializer.load(filepath)
```

---

## Coding Conventions

### File Headers

All Python files include standardized headers:

```python
#!/usr/bin/env python
#####################################################################
# Project:       Juniper
# Sub-Project:   JuniperCascor
# Application:   juniper_cascor
# Purpose:       Juniper Project Cascade Correlation Neural Network
#
# Author:        Paul Calnon
# Version:       0.3.21 (0.7.3)
# File Name:     example_module.py
# File Path:     juniper_cascor/src/module/
#
# Date Created:  YYYY-MM-DD
# Last Modified: YYYY-MM-DD HH:MM:SS TZ
#
# License:       MIT License
# Copyright:     Copyright (c) 2024,2025,2026 Paul Calnon
#
# Description:
#     Brief description of the module.
#
#####################################################################
```

### Import Ordering

Follow the standard Python import order:

```python
# 1. Standard library imports
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# 2. Third-party imports
import numpy as np
import torch
import h5py

# 3. Local application imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cascor_constants.constants import _DEFAULT_LEARNING_RATE
from log_config.logger.logger import Logger
from cascade_correlation.cascade_correlation_config import CascadeCorrelationConfig
```

### Type Hints

Use type hints for all public methods:

```python
def fit(
    self,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int = None,
    x_val: torch.Tensor = None,
    y_val: torch.Tensor = None,
) -> dict:
    """Train the network."""
    ...

def _calculate_correlation(
    self,
    output: torch.Tensor,
    residual_error: torch.Tensor,
) -> Tuple[float, torch.Tensor, torch.Tensor, float, float]:
    """Calculate Pearson correlation (internal method)."""
    ...
```

### Logging Patterns

Use the custom Logger class consistently:

```python
from log_config.logger.logger import Logger

class MyClass:
    def __init__(self):
        self.logger = Logger

    def my_method(self):
        self.logger.trace("Entering my_method")  # Most detailed
        self.logger.verbose("Processing data")    # Detailed
        self.logger.debug("Variable x = 5")       # Debug info
        self.logger.info("Operation complete")    # Normal info
        self.logger.warning("Potential issue")    # Warnings
        self.logger.error("Something failed")     # Errors
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Constants | UPPER_SNAKE_CASE with underscore prefix | `_CASCOR_LOG_LEVEL_NAME` |
| Classes | PascalCase | `CascadeCorrelationNetwork` |
| Methods/Functions | snake_case | `train_candidates` |
| Private methods | underscore prefix | `_prepare_candidate_input` |
| Constructor params | Name-mangled | `_ClassName__param_name` |

### Constructor Parameter Style

The project uses name-mangled parameters for explicit initialization:

```python
class CandidateUnit:
    def __init__(
        self,
        _CandidateUnit__input_size: int,
        _CandidateUnit__activation_function: callable = torch.tanh,
        _CandidateUnit__learning_rate: float = 0.01,
        _CandidateUnit__random_seed: int = None,
    ):
        self.input_size = _CandidateUnit__input_size
        self.activation_function = _CandidateUnit__activation_function
        # ...
```

This prevents accidental parameter passing and makes intent explicit.

---

**Document Version**: 0.3.21  
**Last Updated**: 2026-10-08
