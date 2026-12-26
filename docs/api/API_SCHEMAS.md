# Juniper Cascor - API Schemas

**Version**: 0.3.26
**Last Updated**: 2026-11-23
**Purpose**: Data schema documentation for serialization and data structures

---

## Table of Contents

1. [HDF5 Snapshot Schema](#hdf5-snapshot-schema)
2. [Training History Schema](#training-history-schema)
3. [Training Lifecycle Service Schemas](#training-lifecycle-service-schemas)
4. [Configuration Schema](#configuration-schema)
5. [Data Class Schemas](#data-class-schemas)
6. [JuniperData Artifact Schemas](#juniperdata-artifact-schemas)
7. [Backward Compatibility](#backward-compatibility)

---

## HDF5 Snapshot Schema

The HDF5 snapshot format stores the complete state of a `CascadeCorrelationNetwork` for persistence and reproducibility.

### Top-Level Structure

```bash
snapshot.h5
├── / (root attrs)               # Required format metadata
│   ├── format                   # "juniper.cascor"
│   ├── format_version           # e.g. "2"
│   ├── serializer_version       # e.g. "2.0.0"
│   ├── created                  # ISO timestamp
│   └── juniper_version          # project version string
├── meta/                        # Required
│   ├── attrs.uuid
│   ├── attrs.creation_timestamp
│   ├── attrs.snapshot_counter
│   ├── attrs.current_epoch
│   ├── attrs.patience_counter
│   ├── attrs.best_value_loss
│   ├── attrs.python_version
│   ├── attrs.torch_version
│   └── attrs.h5py_version
├── config/                      # Required
│   └── json_config              # JSON-encoded config (string)
├── weights/                     # Required
│   ├── output_weights           # float32 array
│   ├── output_bias              # float32 array
│   └── hidden_units/            # Group for each unit
│       ├── unit_0/
│       │   ├── weights          # float32 array
│       │   ├── bias             # float32 array
│       │   └── checksum         # bytes
│       ├── unit_1/
│       └── ...
├── training_state/              # Optional (if include_training_state=True)
│   ├── history/                 # Training metrics
│   │   ├── train_loss           # float32 array
│   │   ├── train_accuracy       # float32 array
│   │   ├── value_loss           # float32 array (optional)
│   │   └── value_accuracy       # float32 array (optional)
│   ├── epochs_completed         # int
│   ├── patience_counter         # int
│   ├── best_loss                # float
│   └── snapshot_counter         # int
├── random_state/                # Required for deterministic resume
│   ├── python_random            # bytes (pickled state)
│   ├── numpy_random             # bytes (pickled state)
│   ├── torch_random             # bytes (torch state)
│   └── torch_cuda_random        # bytes (optional, CUDA state)
└── training_data/               # Optional (if include_training_data=True)
    ├── x_train                  # float32 array
    ├── y_train                  # float32 array
    ├── x_val                    # float32 array (optional)
    └── y_val                    # float32 array (optional)
```

### Root Attributes

| Attribute            | Type     | Description                                     |
|----------------------|----------|-------------------------------------------------|
| `format`             | `string` | Serializer format identifier (`juniper.cascor`) |
| `format_version`     | `string` | Serializer format major version                 |
| `serializer_version` | `string` | Serializer implementation version               |
| `created`            | `string` | ISO 8601 creation timestamp                     |
| `juniper_version`    | `string` | Project version string                          |

### `meta` Group Attributes

| Attribute            | Type      | Description                              |
|----------------------|-----------|------------------------------------------|
| `uuid`               | `string`  | UUID identifying this network instance   |
| `creation_timestamp` | `string`  | Snapshot creation timestamp              |
| `snapshot_counter`   | `int64`   | Snapshot count stored on network         |
| `current_epoch`      | `int64`   | Last known epoch counter                 |
| `patience_counter`   | `int64`   | Last known early-stopping patience state |
| `best_value_loss`    | `float64` | Best validation loss seen so far         |
| `python_version`     | `string`  | Python runtime version                   |
| `torch_version`      | `string`  | PyTorch runtime version                  |
| `h5py_version`       | `string`  | h5py runtime version                     |

### `arch` Group Attributes

| Attribute                  | Type     | Description                        |
|----------------------------|----------|------------------------------------|
| `input_size`               | `int64`  | Number of input features           |
| `output_size`              | `int64`  | Number of output classes           |
| `num_hidden_units`         | `int64`  | Current hidden unit count          |
| `max_hidden_units`         | `int64`  | Configured hidden-unit limit       |
| `activation_function_name` | `string` | Active hidden-unit activation name |

### `config` Group

| Field                                    | Type      | Description                              |
|------------------------------------------|-----------|------------------------------------------|
| `config_json`                            | `string`  | JSON-encoded `CascadeCorrelationConfig`  |
| `attrs.activation_function_name`         | `string`  | Quick-access activation function name    |
| `attrs.input_size` / `attrs.output_size` | `int64`   | Quick-access model shape fields          |
| other selected attrs                     | primitive | Learning rate, pool size, patience, etc. |

**Excluded from JSON** (non-serializable):

- `activation_functions_dict`
- `log_config`
- `logger`

### `params/output_layer` Group

| Field                  | Type     | Shape                         | Description                      |
|------------------------|----------|-------------------------------|----------------------------------|
| `weights`              | tensor   | `(input_plus_hidden, output)` | Output layer weights             |
| `bias`                 | tensor   | `(output,)`                   | Output layer bias                |
| `checksums`            | `string` | n/a                           | JSON checksum payload (optional) |
| `optimizer/state_dict` | `string` | n/a                           | JSON optimizer state (optional)  |

**Hidden Unit Subgroups** (`hidden_units/unit_N/`):

| Field                            | Type      | Shape            | Description                      |
|----------------------------------|-----------|------------------|----------------------------------|
| `weights`                        | tensor    | `(connections,)` | Unit input weights               |
| `bias`                           | tensor    | `(1,)`           | Unit bias                        |
| `checksums`                      | `string`  | n/a              | JSON checksum payload            |
| `attrs.correlation`              | `float64` | n/a              | Correlation captured at add-time |
| `attrs.activation_function_name` | `string`  | n/a              | Per-unit activation identifier   |

### `history` Group (Optional)

| Dataset          | Type      | Shape       | Description                       |
|------------------|-----------|-------------|-----------------------------------|
| `train_loss`     | `float32` | `(epochs,)` | Training loss per epoch           |
| `train_accuracy` | `float32` | `(epochs,)` | Training accuracy per epoch       |
| `value_loss`     | `float32` | `(epochs,)` | Validation loss (if provided)     |
| `value_accuracy` | `float32` | `(epochs,)` | Validation accuracy (if provided) |

- `attrs.correlation` (float)
- `weights` dataset (if captured)
- `bias` dataset (if captured)

### `random` Group

| Field                     | Type       | Description                                         |
|---------------------------|------------|-----------------------------------------------------|
| `python_state`            | `uint8[]`  | `pickle.dumps(random.getstate())` bytes             |
| `numpy_state/state_array` | `uint32[]` | NumPy RNG state array                               |
| `numpy_state` attrs       | mixed      | `state_type`, `pos`, `has_gauss`, `cached_gaussian` |
| `torch_state`             | `uint8[]`  | `torch.get_rng_state()` bytes                       |
| `cuda_states/device_N`    | `uint8[]`  | CUDA RNG state per device (if available)            |

### Compression Settings

| Setting            | Default  | Description             |
|--------------------|----------|-------------------------|
| `compression`      | `"gzip"` | Compression algorithm   |
| `compression_opts` | `4`      | Compression level (1-9) |

**Trade-offs**:

- Level 1: Fastest writes, largest files
- Level 4: Balanced (default)
- Level 9: Smallest files, slowest writes

---

## Training History Schema

The training history is a dictionary returned by `fit()` and stored in snapshots.

### Schema

```python
{
    'train_loss': List[float],      # Required
    'train_accuracy': List[float],  # Required
    'value_loss': List[float],      # Optional (if validation data provided)
    'value_accuracy': List[float],  # Optional (if validation data provided)
    'hidden_units_added': List[dict]  # Required
}
```

`value_*` is the canonical in-memory and serialized key family. Serializer load paths
also accept legacy `val_*` keys and normalize them to `value_*`.

### hidden_units_added Entry Schema

```python
{
    "correlation": float,    # Candidate correlation at add-time
    "weights": np.ndarray,   # Candidate weights snapshot (optional in some paths)
    "bias": np.ndarray,      # Candidate bias snapshot (optional in some paths)
}
```

`epoch`, `candidate_id`, and `candidate_uuid` are not currently persisted in
`history["hidden_units_added"]`; consumers should not depend on those fields.

### Example

```python
history = network.fit(x_train, y_train, epochs=100, x_val=x_val, y_val=y_val)

# Access training metrics
print(f"Final loss: {history['train_loss'][-1]}")
print(f"Final accuracy: {history['train_accuracy'][-1]}")

# Access hidden unit info
for unit in history['hidden_units_added']:
    print(f"Added unit with correlation {unit['correlation']:.4f}")
```

---

## Training Lifecycle Service Schemas

The FastAPI service exposes runtime lifecycle and metrics payloads under:

- `GET /v1/training/status`
- `GET /v1/metrics`
- `GET /v1/metrics/history`
- `WS /ws/training`

### Standard REST Envelope

All REST responses are wrapped in:

```python
{
    "status": "success",
    "data": ...,
    "meta": {
        "timestamp": float,
        "version": "0.4.0",
    },
}
```

### `training/status` Data Schema

```python
{
    "state_machine": {
        "status": str,                 # STOPPED|STARTED|PAUSED|COMPLETED|FAILED
        "phase": str,                  # IDLE|OUTPUT|CANDIDATE|INFERENCE
        "paused_phase": Optional[str],
        "has_candidate_state": bool,
    },
    "monitor": {
        "is_training": bool,
        "current_epoch": int,
        "current_hidden_units": int,
        "current_phase": str,          # "output" | "candidate"
        "total_metrics": int,
    },
    "training_state": {
        "status": str,                 # e.g. "Started", "Completed", "Failed"
        "phase": str,                  # e.g. "Output", "Candidate", "Idle"
        "learning_rate": float,
        "max_hidden_units": int,
        "max_epochs": int,
        "max_iterations": int,
        "current_epoch": int,
        "current_step": int,
        "network_name": str,
        "dataset_name": str,
        "threshold_function": str,
        "optimizer_name": str,
        "timestamp": float,
        "phase_detail": str,           # e.g. "training_output", "adding_candidate"
        "grow_iteration": int,         # zero-based grow iteration
        "grow_max": int,
        "best_correlation": float,
        "candidates_trained": int,
        "candidates_total": int,
        "phase_started_at": str,       # ISO 8601 timestamp
        "candidate_epoch": int,        # 1-based candidate epoch from worker progress
        "candidate_total_epochs": int,
    },
    "network_loaded": bool,
    "training_active": bool,
}
```

`max_epochs` and `max_iterations` are intentionally separate:

- `max_epochs` is the output-layer training epoch budget.
- `max_iterations` is the cap on cascade growth iterations.

`phase_detail` currently uses:

- `training_output`
- `training_candidates`
- `adding_candidate`
- `""` (empty string when no active detail)

### Start Command Behavior From Terminal States

For control operations that ultimately invoke `Command.START`:

- If `state_machine.status` is `FAILED` or `COMPLETED`, the state machine auto-resets internally to `STOPPED` first.
- The same `START` command then transitions to `STARTED` with phase `OUTPUT`.
- Clients do not need to call `POST /v1/training/reset` solely to recover from terminal lifecycle states before a new start.

`POST /v1/training/reset` is still the explicit "operator reset" endpoint and additionally clears monitor metrics/history buffer.

### Training Failure Propagation and Ownership

Terminal state updates are owned by `TrainingLifecycleManager._run_training(...)`, the training thread's entry point, which drives `CascorModel.fit(...)` with `_handle_event` as its event sink. The `monitored_fit` wrapper this section used to describe was removed when monitoring moved onto that sink.

- **A clean stop** settles `STOPPED`. That is a `TrainingInterrupted` raised at an interrupt checkpoint, or a stop still requested when the fit returns.
- **Any other exception** settles `FAILED`, from `STARTED` or `PAUSED`, and is re-raised so the training future surfaces it.
- **A normal return** settles `COMPLETED`, including a fit that returns while `PAUSED`: that pause landed after the fit's last interrupt checkpoint and held nothing. `mark_completed` takes `STARTED` or `PAUSED` to `COMPLETED` in one transition, the state machine makes each transition under its own lock, and the pause gate is reopened after it. A `pause` or `resume` that races the settle therefore cannot leave `state_machine.status` `PAUSED` or `STARTED`: it lands before the transition and is settled with the run, or finds `COMPLETED` and is refused (`409`). One whose transition landed just before the settle's still answers `200` and can leave `training_state.status` out of step until the next `start` (see `POST /v1/training/pause`). juniper-cascor 0.10.0 to 0.13.0 left such a run `PAUSED` with no training thread behind it, and refused every `start` until a `stop` or `reset`; 0.3.17 to 0.9.0 left it `PAUSED` too, but accepted a `start` from `PAUSED` (see `POST /v1/training/pause` in [JUNIPER_CASCOR_API_REFERENCE.md](JUNIPER_CASCOR_API_REFERENCE.md#post-v1trainingpause)).
- **Only the run that owns the lifecycle settles it.** A run takes ownership as it enters `_run_training`, before it issues `Command.START`. A fit that returns, is interrupted or fails after a newer run has entered therefore leaves `state_machine`, `training_state`, the final score, the terminal session counter and the monitor session to that run, and logs a WARNING. On the single-worker executor runs are serialized, so this arises only when a run is started after `shutdown()` has dropped the executor while an older fit was still alive (its bounded join timed out). The service calls `shutdown()` only as it exits, so only an in-process caller, such as a test, can reach it.
- **A stop holds against a `start` that follows it.** A stop is cooperative: the fit sees it at its next interrupt checkpoint, or as it returns, and its run settles `STOPPED`. `state_machine.status` reads `STOPPED` at once, so a `start` is accepted while the stopped fit is still running, and its run queues behind that fit. Each run watches the stop signal it was accepted with, and a `start` never clears a raised one (`_stop_event_for_new_run_locked`), so the old fit still stops and settles `STOPPED` before the new run begins, and a later `stop` reaches every run accepted before it, queued ones included. juniper-cascor 0.5.0 to 0.13.0 cleared the signal on every `start`, and on a live swap whose join on the old fit timed out: the old fit trained on to its end, `mark_completed` was refused from `STOPPED`, and `training_state.status` became `Completed` beside `state_machine.status` `STOPPED`, with a successful session counted.
- **Still possible, and not a wedge:** the settle writes `Completed` whatever `mark_completed` answers, so a `stop` that lands after its stop check, while it computes the final score, leaves `STOPPED` beside `Completed`, keeps that score and counts a successful session, and a `reset` that lands between `mark_completed` and that write leaves the same pair. The failure settle writes whatever `mark_failed` answers too: a stopped fit that raises as it unwinds leaves `training_state.status` `Failed` beside `state_machine.status` `STOPPED` and counts a failed session. The next `start` runs.
- **Known, not fixed: a stopped fit runs on until its next checkpoint, and the status fields do not show it.** From the moment of the stop `state_machine.status` reads `STOPPED` and `training_active` `false`, so every request that is admitted on those fields is admitted while the fit is still alive:
  - A `start` binds its dataset and params, and with `start_fresh` replaces the model, under that fit, then queues its run. A `start` that is refused later than its FSM check (a failed staged fetch, inline data wider than the network, a candidate-pool triple that cannot hold) has already bound the inline data it carried, and one refused for its params has, with `start_fresh`, already replaced the model too; one refused by the FSM check has changed nothing. Neither cancels the stop.
  - The snapshot `restore`, `retrain`, `resume` and `replay` verbs load their model under that fit. Its settle then still writes `training_state.status` `Stopped`, counts a cancelled session and ends the monitor session (`state_machine.status` keeps the verb's state: the settle's `STOP` is refused from it), and a fit that returns without meeting another checkpoint first drains the loaded model's history rows into the live metrics buffer.
  - A run that is already queued when one of those verbs lands still enters once the stopped fit has unwound, whatever `state_machine.status` then reads. After a `restore` it trains the restored model while the FSM reads `INVESTIGATING`: its `START` is refused and ignored, `training_active` stays `false`, `stop` and `pause` are refused (`409`), and it ends `training_state.status` `Completed` beside `state_machine.status` `INVESTIGATING` with a successful session counted. `reset` stops it at its next checkpoint.
  - A fit that reaches no further checkpoint and does not return keeps the single training worker: each later `start` answers `200` and its run never begins, and `reset` does not free it.
- **A `pause` holds only the run it was accepted for, and a `pause` or `resume` that loses its race is refused.** `pause_training` makes its check, its transition and its close of the pause gate one step under a lock of the gate's own, which `resume_training` also takes, and which a `start` or a live swap takes to reopen the gate before it submits its run; a `stop`, a `reset` and a run's settle do not take it. A `pause` whose transition is refused, because a `stop`, a `reset` or the run's own settle moved `state_machine.status` after the check, reopens the gate and answers `409`, as a `pause` sent a moment later does. A `pause` is also refused (`409`) while the run that owns the lifecycle has its stop raised, as one sent after a `stop` is: after a live swap has stopped the old fit, `state_machine.status` reads `STARTED` for that fit until it settles, and the swapped run, queued behind it once the swap's join on it has timed out, trains on. A `resume` whose transition is refused, because a `stop`, a `reset` or the paused run's own settle moved `state_machine.status` off `PAUSED` after its check, answers `409` and writes nothing. Every settle a run owns reopens the gate after its transition, so a pause ends with the run it held. In juniper-cascor 0.14.0 a `pause` whose check passed just before a `stop` and a `start` landed closed the gate the `start` had reopened and still reported success (`/ws/control` acknowledged it with `status` `success` and `paused`), with `state_machine.status` `STOPPED` beside `training_state.status` `Paused`; the new run was then held at its first checkpoint with `state_machine.status` `STARTED`, `training_state.status` `Started` and `training_active` `true`, `resume` and `start` answered `409`, a `pause` then a `resume` freed it, and a `stop` or a `reset` ended it there. After a live swap whose join on the old fit timed out, a `pause` sent while that fit still ran, over REST too, was accepted for it, and once it stopped the swapped run was held the same way (`resume` answered `409`; a `pause` then a `resume` freed it). A `resume` that lost its race answered `200` and left `training_state.status` `Started` beside `STOPPED` or `COMPLETED`.

Consumers should treat the lifecycle status fields (`state_machine.status`, `training_state.status`) as authoritative for failure outcomes instead of inferring from thread implementation details.

### `metrics/history` Entry Schema

Entries in `GET /v1/metrics/history` and `WS /ws/training` `metrics` messages:

```python
{
    "epoch": int,                       # training-step index OR within-pass epoch (see kind)
    "timestamp": str,                   # ISO 8601 timestamp
    "loss": float,
    "accuracy": Optional[float],        # null for output-phase callback emissions
    "learning_rate": float,
    "hidden_units": int,
    "phase": str,                       # "output" | "candidate"
    "validation_loss": Optional[float],
    "validation_accuracy": Optional[float],
    "kind": str,                        # "training_step" | "output_epoch" (C2b)
    # C7 (U-4) scalar evaluation metrics — always present, nullable.
    # Populated on the terminal training_step row of each drain when
    # JUNIPER_CASCOR_EVAL_METRICS_ENABLED is on; null on output_epoch rows
    # and when disabled / undefined for the batch.
    "f1": Optional[float],
    "precision": Optional[float],
    "recall": Optional[float],
    "roc_auc": Optional[float],
}
```

`GET /v1/metrics` (snapshot) additionally exposes a self-describing `eval_metrics` block:

```python
{
    "enabled": bool,                    # JUNIPER_CASCOR_EVAL_METRICS_ENABLED
    "average": str,                     # "macro" | "weighted" | "binary"
    "split": Optional[str],             # "validation" | null (no validation split: the live scalars are not computed)
    "n_samples": Optional[int],
    "n_classes": Optional[int],
    "undefined": dict,                  # metric_key -> reason (empty when all defined)
    "final": Optional[dict],            # the finished model's once-only score (below); null until a run completes
}
```

Whole-metric undefined reasons: `empty_batch`, `single_class`, `invalid_output`.

`eval_metrics.final` (cascor#582) scores the finished model once, after the last weight update of a run that completes successfully, on the **reported** partition: the test split when one is loaded, else the validation split. It is cleared when the next run starts, so it stays `null` after a stopped or failed run. It is also `null` when eval metrics are disabled or no reportable split is loaded. Unlike the live fields above it carries `accuracy`, using the same definition as `train_accuracy` / `val_accuracy`:

```python
{
    "f1": Optional[float],
    "precision": Optional[float],
    "recall": Optional[float],
    "roc_auc": Optional[float],
    "accuracy": Optional[float],        # final block only; null only for empty_batch / invalid_output, never single_class
    "average": str,                     # "macro" | "weighted" | "binary"
    "n_samples": int,
    "n_classes": int,
    "undefined": dict,                  # metric_key -> reason, accuracy included
    "split": str,                       # "test" | "validation" -- the rows every number above was scored on
    "final": True,
}
```

### Callback-Driven Emission Granularity

The lifecycle manager can receive callback-driven updates from core training code:

- Output-layer callback emits at epoch 1, every 25 epochs, and final epoch.
- Grow callback emits once per grow iteration after best candidate selection.
- Candidate callback emits at epoch 1, every 50 epochs, and final epoch per candidate.

This means `metrics/history` may contain:

- Dense history-derived metrics (from network history extraction), and
- Additional coarse-grained callback emissions for real-time UX updates.

Consumers should treat `accuracy` as nullable and avoid assuming fixed interval spacing.

### WebSocket `candidate_progress` Message Schema

`WS /ws/training` can emit candidate training progress messages:

```python
{
    "type": "candidate_progress",
    "timestamp": float,               # unix timestamp
    "data": {
        "candidate_id": int,
        "candidate_uuid": str,
        "epoch": int,                 # 1-based epoch index
        "total_epochs": int,
        "correlation": float,
    },
}
```

Behavior constraints:

- Messages are best-effort under queue pressure (`put_nowait` drop-on-full behavior in worker loop).
- `training_state.candidate_epoch` and `training_state.candidate_total_epochs` are updated from this stream.

### WebSocket Connection and Replay Schemas

`WS /ws/training` uses personal messages during connection setup and resume.
These messages are sent directly to the connecting client and therefore do not
carry broadcast `seq` fields.

**`connection_established`**:

```python
{
    "type": "connection_established",
    "timestamp": float,
    "data": {
        "connections": int,
        "server_instance_id": str,
        "server_start_time": float,       # monotonic timestamp
        "replay_buffer_capacity": int,
    },
}
```

**Client resume request**:

```python
{
    "type": "resume",
    "data": {
        "last_seq": int,
        "server_instance_id": str,
    },
}
```

**Resume outcomes**:

```python
{
    "type": "resume_ok",
    "timestamp": float,
    "data": {"replayed_count": int},
}
```

```python
{
    "type": "resume_failed",
    "timestamp": float,
    "data": {"reason": "malformed_resume" | "server_restarted" | "out_of_range"},
}
```

The server replays buffered broadcast messages with `seq > last_seq` only after
`resume_ok`. A failed or absent resume falls back to the fresh-connect flow.
After the replay it sends any broadcast made while the replay was being sent, and
only then adds the socket to the live stream, so no `seq > last_seq` is skipped;
`replayed_count` counts the replay snapshot only. A resume that cannot be completed
that way once `resume_ok` is sent (that send or a later one fails or times out, or the
replay buffer evicts a message the client still needs) is closed with code `1011`,
reason `Resume replay incomplete`, rather than continued with a gap; the client should
reconnect and resume again. A `last_seq` that is not a plain integer (`NaN`,
`Infinity`, a fraction, a boolean, a string) is answered `malformed_resume`, as is a
frame whose `data` is not an object, and a `last_seq` above the last `seq` numbered is
answered `out_of_range`. A negative `last_seq` is read as `0`: the client holds nothing.
These answers, for 60 resume frames in four server states, are the table
`src/tests/fixtures/ws_resume_answers.json`, which
`src/tests/unit/api/test_websocket_resume_answer_table.py` drives against this app over a
real WebSocket, and which is byte-identical to juniper-ml's
`juniper-service-core/tests/fixtures/ws_resume_answers.json`, the copy juniper-service-core's
handler is tested against.

### WebSocket Metrics Back-fill Schema

Fresh `WS /ws/training` connects receive an `initial_metrics` burst after the
initial state. Clients can request another burst later with
`{"type": "subscribe_metrics", "data": {"max_count": N}}`.

```python
{
    "type": "initial_metrics",
    "timestamp": float,
    "data": {
        "metrics": [dict],
        "count": int,
        "current_seq": int,
    },
}
```

Constraints:

- `current_seq` is the latest broadcast sequence number at send time; the
  `initial_metrics` envelope itself has no `seq`.
- `max_count` is clamped to the server cap (`ws_initial_metrics_count` when
  nonzero, otherwise `100`; default `100`). Setting `ws_initial_metrics_count=0`
  disables only the automatic fresh-connect burst.
- If metrics history is unavailable, the server sends an empty `metrics` list.

### WebSocket Chunked Message Schema

Broadcast and personal messages whose serialized JSON exceeds
`ws_max_message_size_bytes` (default `60_000`) are split into
`chunked_message` envelopes before send. Broadcast chunks receive normal `seq`
and replay-buffer entries; personal chunks do not.

```python
{
    "type": "chunked_message",
    "timestamp": float,
    "seq": int,                         # broadcast chunks only
    "emitted_at_monotonic": float,      # broadcast chunks only
    "data": {
        "chunk_id": str,
        "chunk_index": int,             # zero-based
        "total_chunks": int,
        "original_type": str,
        "payload": str,                 # JSON slice of the original envelope
    },
}
```

Clients reconstruct a logical message by grouping chunks by `chunk_id`, sorting
by `chunk_index`, concatenating `payload`, and parsing the resulting JSON.

### WebSocket Control Response Schema

`WS /ws/control` responses intentionally have no `seq`; the control channel has
no replay buffer.

Normal success/error acknowledgments use the standard envelope:

```python
{
    "type": "command_response",
    "timestamp": float,
    "data": {
        "command": "start" | "stop" | "pause" | "resume" | "reset" | "set_params" | str,
        "status": "success" | "error",
        "command_id": str,              # optional echo
        "result": dict,                 # success only, optional
        "error": str,                   # error only, optional
        "code": str,                    # error only, e.g. "unknown_command" or "invalid_params"
    },
}
```

The per-connection leaky-bucket limiter returns a legacy flat response and
keeps the socket open:

```python
{
    "type": "command_response",
    "command": str,
    "status": "rate_limited",
    "retry_after": float,
    "command_id": str,                  # optional echo
}
```

---

## Configuration Schema

### CascadeCorrelationConfig

| Field                     | Type              | Default      | Description                                                                   |
|---------------------------|-------------------|--------------|-------------------------------------------------------------------------------|
| `input_size`              | `int`             | `2`          | Number of input features                                                      |
| `output_size`             | `int`             | `2`          | Number of output classes                                                      |
| `learning_rate`           | `float`           | `0.01`       | Output layer learning rate                                                    |
| `candidate_learning_rate` | `float`           | `0.01`       | Candidate training learning rate                                              |
| `candidate_pool_size`     | `int`             | `16`         | Candidates per training round                                                 |
| `candidate_epochs`        | `int`             | `100`        | Epochs per candidate                                                          |
| `init_output_weights`     | `str`             | `"zero"`     | Output-weight init mode for newly added hidden units (`"zero"` or `"random"`) |
| `candidate_weight_selection` | `str`          | `"best"`     | Weights a trained candidate keeps: `"best"` (its epoch of highest correlation) or `"last"` (as training left them, the earlier behavior). The reported correlation is that of the weights kept. |
| `output_epochs`           | `int`             | `100`        | Epochs for output layer training                                              |
| `epochs_max`              | `int`             | `1000`       | Legacy no-op: stored on the network but never read by the training loop (C2b/Q1 — the API reports a value derived from the granular limits) |
| `max_iterations`          | `int`             | `1000`       | Maximum cascade growth iterations                                             |
| `max_hidden_units`        | `int`             | `50`         | Maximum network growth                                                        |
| `correlation_threshold`   | `float`           | `0.001`      | Minimum correlation for selection                                             |
| `patience`                | `int`             | `10`         | Early stopping patience                                                       |
| `target_accuracy`         | `float`           | `0.95`       | Stop when accuracy reached                                                    |
| `random_seed`             | `int`             | `42`         | For reproducibility                                                           |
| `generate_plots`          | `bool`            | `True`       | Enable visualization                                                          |
| `activation_function`     | `callable`        | `torch.tanh` | Hidden unit activation                                                        |
| `optimizer_config`        | `OptimizerConfig` | `None`       | Optimizer settings                                                            |

`init_output_weights` behavior constraints:

- `"zero"` (default): initialize the new output-layer rows introduced by growth to zeros.
- `"random"`: initialize those new rows with `torch.randn(...) * 0.1`.
- Existing output-layer rows are copied from the pre-growth state in both modes.

### OptimizerConfig

| Field            | Type    | Default  | Description                               |
|------------------|---------|----------|-------------------------------------------|
| `optimizer_type` | `str`   | `'Adam'` | `'Adam'`, `'SGD'`, `'RMSprop'`, `'AdamW'` |
| `learning_rate`  | `float` | `0.01`   | Learning rate                             |
| `momentum`       | `float` | `0.9`    | Momentum (SGD, RMSprop)                   |
| `beta1`          | `float` | `0.9`    | Beta1 (Adam, AdamW)                       |
| `beta2`          | `float` | `0.999`  | Beta2 (Adam, AdamW)                       |
| `weight_decay`   | `float` | `0.0`    | Weight decay                              |
| `epsilon`        | `float` | `1e-8`   | Epsilon for stability                     |
| `amsgrad`        | `bool`  | `False`  | Use AMSGrad variant                       |

### JSON Serialization

When saved to HDF5, the config is serialized as JSON with these exclusions:

```python
EXCLUDED_CONFIG_FIELDS = [
    'activation_functions_dict',
    'log_config',
    'logger',
]
```

After loading, these fields are re-initialized from defaults.

### Service Request Models (Training Limits)

`max_iterations` is a first-class API field in these request schemas:

- `POST /v1/network` (`NetworkCreateRequest`): includes `max_iterations` (`int`, `ge=1`)
- `PATCH /v1/training/params` (`TrainingParamUpdateRequest`): includes `max_iterations` (`Optional[int]`, `ge=1`)

Current behavior note:

- `GET /v1/training/params` currently does not include `max_iterations` in its response payload.

---

## Data Class Schemas

### TrainingResults

Returned by `train_candidates()` method.

| Field                   | Type                  | Description                        |
|-------------------------|-----------------------|------------------------------------|
| `epochs_completed`      | `int`                 | Total epochs across all candidates |
| `candidate_ids`         | `List[int]`           | Pool indices of trained candidates |
| `candidate_uuids`       | `List[str]`           | UUIDs of trained candidates        |
| `correlations`          | `List[float]`         | Final correlations achieved        |
| `candidate_objects`     | `List[CandidateUnit]` | Trained candidate objects          |
| `best_candidate_id`     | `int`                 | Index of best candidate            |
| `best_candidate_uuid`   | `str`                 | UUID of best candidate             |
| `best_correlation`      | `float`               | Best correlation achieved          |
| `best_candidate`        | `CandidateUnit`       | Best candidate object              |
| `success_count`         | `int`                 | Successfully trained candidates    |
| `successful_candidates` | `int`                 | Alias for success_count            |
| `failed_count`          | `int`                 | Failed candidate trainings         |
| `error_messages`        | `List[str]`           | Error messages from failures       |
| `max_correlation`       | `float`               | Maximum correlation seen           |
| `start_time`            | `datetime`            | Training start time                |
| `end_time`              | `datetime`            | Training end time                  |

### CandidateTrainingResult

Returned by `CandidateUnit.train_detailed()`.

| Field              | Type            | Default | Description                        |
|--------------------|-----------------|---------|------------------------------------|
| `candidate_id`     | `int`           | `-1`    | Pool index                         |
| `candidate_uuid`   | `str`           | `None`  | Candidate UUID                     |
| `correlation`      | `float`         | `0.0`   | Final correlation                  |
| `candidate`        | `CandidateUnit` | `None`  | Trained candidate object           |
| `best_corr_idx`    | `int`           | `-1`    | Output index with best correlation |
| `all_correlations` | `List[float]`   | `[]`    | Correlation per epoch              |
| `norm_output`      | `torch.Tensor`  | `None`  | Normalized output                  |
| `norm_error`       | `torch.Tensor`  | `None`  | Normalized error                   |
| `numerator`        | `float`         | `0.0`   | Correlation numerator              |
| `denominator`      | `float`         | `1.0`   | Correlation denominator            |
| `success`          | `bool`          | `True`  | Training succeeded                 |
| `epochs_completed` | `int`           | `0`     | Epochs actually run                |
| `error_message`    | `str`           | `None`  | Error if failed                    |

### CandidateParametersUpdate

Used internally for weight updates.

| Field            | Type           | Default | Description             |
|------------------|----------------|---------|-------------------------|
| `x`              | `torch.Tensor` | `None`  | Input data              |
| `y`              | `torch.Tensor` | `None`  | Target data             |
| `residual_error` | `torch.Tensor` | `None`  | Current residual        |
| `learning_rate`  | `float`        | `0.01`  | Update learning rate    |
| `norm_output`    | `torch.Tensor` | `None`  | Normalized output       |
| `norm_error`     | `torch.Tensor` | `None`  | Normalized error        |
| `best_corr_idx`  | `int`          | `-1`    | Best correlation index  |
| `numerator`      | `float`        | `0.0`   | Correlation numerator   |
| `denominator`    | `float`        | `1.0`   | Correlation denominator |
| `success`        | `bool`         | `True`  | Update succeeded        |

### CandidateCorrelationCalculation

Result of correlation calculation.

| Field              | Type           | Default | Description             |
|--------------------|----------------|---------|-------------------------|
| `correlation`      | `float`        | `0.0`   | Computed correlation    |
| `best_corr_idx`    | `int`          | `-1`    | Best output index       |
| `best_norm_output` | `torch.Tensor` | `None`  | Best normalized output  |
| `best_norm_error`  | `torch.Tensor` | `None`  | Best normalized error   |
| `numerator`        | `float`        | `0.0`   | Correlation numerator   |
| `denominator`      | `float`        | `0.0`   | Correlation denominator |
| `output`           | `torch.Tensor` | `None`  | Raw output              |
| `residual_error`   | `torch.Tensor` | `None`  | Residual error          |

### ValidateTrainingInputs

Input validation for training.

| Field              | Type         | Description               |
|--------------------|--------------|---------------------------|
| `epoch`            | `int`        | Current epoch             |
| `max_epochs`       | `int`        | Maximum epochs            |
| `patience_counter` | `int`        | Current patience          |
| `early_stopping`   | `bool`       | Early stopping enabled    |
| `train_accuracy`   | `float`      | Current training accuracy |
| `train_loss`       | `float`      | Current training loss     |
| `best_value_loss`  | `float`      | Best validation loss      |
| `x_train`          | `np.ndarray` | Training inputs           |
| `y_train`          | `np.ndarray` | Training targets          |
| `x_val`            | `np.ndarray` | Validation inputs         |
| `y_val`            | `np.ndarray` | Validation targets        |

### ValidateTrainingResults

Result of validation.

| Field              | Type    | Description         |
|--------------------|---------|---------------------|
| `early_stop`       | `bool`  | Should stop early   |
| `patience_counter` | `int`   | Updated patience    |
| `best_value_loss`  | `float` | Updated best loss   |
| `value_output`     | `float` | Validation output   |
| `value_loss`       | `float` | Validation loss     |
| `value_accuracy`   | `float` | Validation accuracy |

---

## JuniperData Artifact Schemas

JuniperData provides dataset generation and artifact storage. This section documents the schemas for dataset metadata and NPZ artifacts.

> **Note**: The project uses a clear separation between serialization formats:
>
> - **HDF5** (`.h5`): Network snapshots, model weights, and training state
> - **NPZ** (`.npz`): Dataset artifacts (input features and labels)

### Dataset Metadata Schema

Response from `POST /v1/datasets`:

```python
{
    "id": str,              # Unique dataset identifier
    "generator": str,       # Generator name (e.g., "SpiralGenerator")
    "params": dict,         # Parameters used for generation
    "created_at": str,      # ISO timestamp
    "artifact_path": str,   # Path to stored artifact (if persisted)
}
```

### NPZ Artifact Schema

Downloaded via `download_artifact_npz()`:

| Array Name | Type    | Shape                  | Description                       |
|------------|---------|------------------------|-----------------------------------|
| `x`        | float32 | (n_samples, 2)         | Input features (x, y coordinates) |
| `y`        | float32 | (n_samples, n_classes) | One-hot encoded labels            |

---

## Backward Compatibility

### Version Handling

The HDF5 file stores serializer/version information in root attributes:

```python
# Reading version
with h5py.File('snapshot.h5', 'r') as f:
    format_name = f.attrs.get('format', 'unknown')
    format_version = f.attrs.get('format_version', 'unknown')
    serializer_version = f.attrs.get('serializer_version', 'unknown')
```

### Compatibility Matrix

| File Version | Loader Version | Status                   |
|--------------|----------------|--------------------------|
| 0.3.x        | 0.3.21         | ✅ Compatible            |
| 0.2.x        | 0.3.21         | ⚠️ May require migration |
| 0.1.x        | 0.3.21         | ❌ Not compatible        |

### Breaking Changes by Version

**0.3.0 → 0.3.5**:

- Changed `CandidateTrainingResult` field names (`candidate_index` → `candidate_id`)
- Standardized history keys on `value_loss` / `value_accuracy` with loader fallback for legacy `val_loss` / `val_accuracy`

**0.3.5 → 0.3.19**:

- Renamed `constants/` → `cascor_constants/` (code change, not HDF5)

**0.3.19 → 0.3.20**:

- Added profiling module (no HDF5 changes)

### Migration Guidance

If loading older snapshots fails:

1. **Check version**: Read the metadata to identify file version
2. **Common issues**:
   - Missing `random/python_state` → Pre-0.1.1 file
   - Wrong history keys → Pre-0.3.5 file
3. **Migration script** (if needed):

```python
import h5py
import pickle

def migrate_old_snapshot(old_path, new_path):
    """Migrate pre-0.3.5 snapshot to current format."""
    with h5py.File(old_path, 'r') as old, h5py.File(new_path, 'w') as new:
        # Copy all groups
        for key in old.keys():
            old.copy(key, new)

        # Normalize legacy val_* history keys to canonical value_*
        if 'training_state/history/val_loss' in new:
            new.move('training_state/history/val_loss',
                    'training_state/history/value_loss')

        # Update serializer format attributes
        new.attrs['format'] = 'juniper.cascor'
        new.attrs['format_version'] = '2'
        new.attrs['serializer_version'] = '2.0.0'
```

### Checksum Verification

Each hidden unit has a checksum for data integrity:

```python
import hashlib
import json

import h5py


def verify_unit_checksum(filepath, unit_index):
    with h5py.File(filepath, "r") as f:
        unit = f[f"hidden_units/unit_{unit_index}"]
        weights = unit["weights"][()]
        bias = unit["bias"][()]
        checksums = json.loads(unit["checksums"].asstr()[()])

        weights_ok = checksums.get("weights") == hashlib.sha256(weights.tobytes()).hexdigest()
        bias_ok = checksums.get("bias") == hashlib.sha256(bias.tobytes()).hexdigest()
        return weights_ok and bias_ok
```

If verification fails:

- File may be corrupted
- Do not use for training (may produce incorrect results)
- Restore from backup or earlier snapshot

---

**Document Version**: 0.3.26
**Last Updated**: 2026-11-23
