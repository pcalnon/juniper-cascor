# Candidate objective and candidate optimizer as metaparameters: design

**Project**: Juniper
**Sub-Project**: juniper-cascor
**Author**: Paul Calnon
**License**: MIT License
**Version**: 0.6.0
**Date**: 2026-12-24
**Status**: Design. The Overtoad ruled the two metaparameters and their defaults on 2026-12-24 (§2); the choices in §9 are recommendations and are his to rule, and no code of those two selectors exists. A third selector, `candidate_weight_selection`, was directed on 2026-12-26 and is built on the same path (§11); the Overtoad ruled its default the same day (W2), and later that day that remote workers must carry it before anything is released (§11.6), and he accepted W11 and the release order on 2026-12-26 (§11.6.5, §11.6.6); its other decisions are provisional.
**Related**: `juniper-canopy/notes/JUNIPER_2026-12-24_JUNIPER-CANOPY_CANDIDATE-OBJECTIVE-AND-OPTIMIZER-METAPARAMETERS-DESIGN.md` (the dashboard side); `juniper-cambium/notes/JUNIPER_2026-12-23_JUNIPER-CAMBIUM_SUB-PROJECT-PLAN-AND-STATUS.md` (the sub-project that tracks this work, its §5.2 and §5.3)

---

juniper-cascor trains a candidate unit differently from the paper it implements on two points, and both are hard-coded. This design makes each a metaparameter with the current behavior as its default and the paper's as a second value, and it lays out the further values worth adding.

It matters because juniper-cascor is the platform's reference Cascade-Correlation. A result cannot be compared with a published one, and the two choices cannot be studied, while neither can be changed. The rest of this note says what the code does today, what the selectors are, every place a selector must travel, what the other candidate values are, and what is left to rule.

## 1. What the code does today, against the paper

Read at juniper-cascor `2cd89ac`; the files cited are unchanged at `origin/main` `9beb5ee`. The paper is Fahlman and Lebiere, "The Cascade-Correlation Learning Architecture", Advances in Neural Information Processing Systems 2 (1990), <https://proceedings.neurips.cc/paper_files/paper/1989/file/69adc1e107f7f7d035d7baf04342e1ca-Paper.pdf>.

| Point | The paper | juniper-cascor |
|---|---|---|
| What a candidate maximizes | S, "the sum over all output units o of the magnitude of the correlation (or, more precisely, the covariance)" between the candidate's value and the residual error at o | The absolute **Pearson correlation** with the residual at **one** output, the one it correlates with best (`CandidateUnit._calculate_correlation`, `_get_correlations`, `src/candidate_unit/candidate_unit.py`) |
| How a candidate's weights are moved | "we use the quickprop update rule" | A plain step along the autograd gradient, `weights -= learning_rate * grad`, with no per-weight state (`CandidateUnit._update_weights_and_bias`) |
| How the output weights are trained | quickprop | A torch optimizer chosen by `optimizer_type`, default Adam, from a registry of 15 torch optimizers, of which the API accepts 14; none is quickprop (`CascadeCorrelationNetwork._create_optimizer`) |

Two facts about the present code decide the shape of the change.

**The objective exists twice.** `_calculate_correlation` computes the value that is reported and compared across the pool. `_update_weights_and_bias` computes it again, with autograd, and that second copy is what the weights follow. A selector that changed one and not the other would train on one objective and select on another without any error.

**The objective is not summed over outputs.** For a network with several outputs the unit picks its best output and trains against that column only. The paper's S adds the magnitudes over all outputs. So "the paper's objective" differs from today's in two ways at once: no normalization, and a sum where there is now a maximum.

`docs/REFERENCE.md` describes the output pass as "(quickprop/backprop)". That line is wrong today and is corrected by the change that adds quickprop.

## 2. What is ruled

The Overtoad, 2026-12-24:

- The candidate **objective** is a metaparameter. The default, now and going forward, is the normalized Pearson correlation. The paper's covariance is the second value.
- The candidate **training mechanism** is a metaparameter. The default, now and going forward, is plain gradient ascent. The paper's quickprop is the second value.
- Each is selectable by parameter and by environment variable, is exposed in the REST API, and is displayed and editable in juniper-canopy.
- Other objectives and training mechanisms are to be considered and may be wired in (§6).
- The first step is to record the enhancement in the design and status documents of juniper-cascor and juniper-canopy, tracked by the Cambium sub-project. This note is that step for juniper-cascor.

## 3. The two selectors

| Name | Values in the first release | Default | Follows the precedent of |
|---|---|---|---|
| `candidate_objective` | `"correlation"`, `"covariance"` | `"correlation"` | `candidate_learning_rate` (a candidate setting) |
| `candidate_optimizer_type` | `"gradient_ascent"`, `"quickprop"` | `"gradient_ascent"` | `optimizer_type` (the output layer's selector) |

- `"correlation"` is today's arithmetic, unchanged: absolute Pearson correlation with the best single output.
- `"covariance"` is the paper's S: the sum over outputs of the absolute covariance, not normalized.
- `"gradient_ascent"` is today's update, unchanged, on the code path it has now. It is not re-expressed as torch SGD, so that the default stays bit-identical.
- `"quickprop"` is Fahlman's rule (§5).

Every objective is a differentiable scalar of the candidate's output, and every optimizer consumes a gradient, so each objective works with each optimizer. Quickprop needs the full-batch gradient, which is what candidate training computes.

One pairing needs care. The covariance's gradient is proportional to the size of the residual, so under `"gradient_ascent"` with a fixed learning rate a candidate's steps shrink as the network's error shrinks. The correlation's gradient does not depend on the residual's scale. Kwok and Yeung (1997, their Section IV) describe this stall under first-order ascent and use quickprop for that reason.

The learning rate that suits `"correlation"` is therefore not the one that suits `"covariance"`, and the tests of §10 include that pairing late in a run.

**The default must not move.** A network built with neither selector set trains exactly as it does today. The acceptance test is a fixed seed whose candidate weights after a fixed number of epochs are equal before and after the change.

## 4. The objective

### 4.1 One function, used for training and for scoring

The two copies of §1 become one function in a new module beside the unit, for example `src/candidate_unit/candidate_objectives.py`, which the unit calls from both places:

```text
objective(output (rows,), residual (rows, outputs)) -> value (a differentiable scalar), best_output (int)
```

A registry maps a name to that function. The API accepts only the built-in names. A library user can register another function under a new name, which is how Cambium would later try a score that knows about a unit's memory without changing juniper-cascor.

### 4.2 What the two objectives reward

For one output with residual `e`, a centered candidate output `v`, and `n` rows:

- covariance: `|sum(v_c * e_c)|`
- correlation: `|sum(v_c * e_c)| / (norm(v_c) * norm(e_c))`

A linear output unit that takes `v` as a new input can lower that output's squared error by at most `sum(v_c * e_c)^2 / sum(v_c^2)`, which is the centered error sum of squares times the squared correlation. (This is the least-squares fit of `e` on `v` and a constant; it is derived here, not quoted.) So for a single output, maximizing the correlation is maximizing the error the new unit can remove.

The covariance multiplies that by the spread of `v`, so it also rewards a candidate for a large output swing, which a `tanh` or sigmoid unit gets by saturating. Hwang, You, Lay and Jou (1996) make that argument against the correlation criterion for regression, and Prechelt (1997) reports that covariance training was usually worse than error minimization on regression problems and often better on classification. (Both are summarized from Cambium's catalogue entries; Hwang's paper was read as an abstract only.)

So the default is not an arbitrary departure: on one output it is the error-reduction objective. The covariance is the paper's, and it is what a comparison with a published Cascade-Correlation result needs.

### 4.3 What a non-normalized objective breaks

The correlation lies in 0 to 1 and several settings assume that scale. The covariance has the units of the data.

| Consumer of the candidate's score | Under `"covariance"` |
|---|---|
| Choosing the winner of a pool | Compare candidates on the objective they were trained on. |
| `correlation_threshold` (a floor in 0 to 1) | Keeps its meaning: it is applied to the Pearson correlation, which is computed and reported for every candidate whatever the objective. |
| Early stopping (`candidate_convergence_threshold`, an absolute improvement) | Needs a scale-free test; recommended: relative improvement of the objective (§9, M3). |
| `CandidateTrainingResult.correlation`, the WebSocket candidate messages, canopy's correlation displays | Keep carrying the Pearson correlation. A new field, `objective_value`, carries what was maximized. |

## 5. The optimizer

A second registry maps `candidate_optimizer_type` to an update rule. `"gradient_ascent"` keeps the present code. `"quickprop"` is new code; nothing named quickprop exists in the repository.

**Quickprop** (Fahlman, "Faster-Learning Variations on Back-Propagation: An Empirical Study", 1988) keeps, for each weight, the previous slope and the previous step, treats the error along that weight as a parabola, and steps to the parabola's minimum: `step(t) = step(t-1) * slope(t) / (slope(t-1) - slope(t))`.

It adds a limit on how much a step may grow over the last one, a plain gradient term for the first step and for a slope that keeps its sign, and a weight decay. It brings its own settings (the growth limit, the gradient-term rate, the decay).

- It is implemented as a `torch.optim.Optimizer` subclass in `src/candidate_unit/`, so that it ships in juniper-cascor-model and can be added to the output layer's registry as well (§9, M7).
- Its rules for the first step and for same-sign slopes, and its constants, are transcribed from Fahlman's report and reference code when it is written, and the source of each is cited in the code. They are not taken from memory, and this note states no constant.
- Its defining test: on a quadratic it reaches the minimum in one step after the first.

## 6. Other values worth adding

Considered at the Overtoad's direction. None is in the first release; §9 (M6) asks which to build and in what order. Sources are in Cambium's catalogue, `juniper-cambium/notes/JUNIPER_2026-12-23_JUNIPER-CAMBIUM_BIBLIOGRAPHY.md`.

**Objectives.**

| Value | What it is | Why it is interesting | Cost |
|---|---|---|---|
| `"error_reduction"` | `sum over outputs of cov(v, e_o)^2 / var(v)`: the squared error a linear output layer can remove with the unit (§4.2), summed over outputs | Does not reward saturation, and weighs each output by the error there. Kwok and Yeung (1997) derive a family of such objectives that keeps a constructive algorithm convergent with frozen input weights; their exact forms are transcribed from the paper before this is built. | Low: one more function |
| `"correlation_sum"` | Pearson correlation summed over outputs | Separates the two differences of §1 (normalization, and sum against maximum), so a study can attribute an effect to one of them | Low |
| `"error_minimization"` | The candidate carries trial output weights and is trained to lower the residual error directly; Prechelt (1997) studies it as Fahlman's Cascade 2 | The strongest published alternative for regression | Medium: a candidate gains output weights, which changes the unit, its result and the worker payload |

**Optimizers.**

| Value | What it is | Why it is interesting | Cost |
|---|---|---|---|
| `"rprop"` | Sign-based steps with a per-weight step size | Prechelt's study of the Cascade-Correlation family trained every variant with RPROP, and it needs no learning rate | Low: torch has it, and candidate training is full-batch as it requires |
| `"adam"` | Adam on the negated objective | canopy's demo mode already trains its candidates with Adam, and Cambium's numpy pool does too, so it makes those comparable | Low |
| `"lbfgs"` | A quasi-Newton method over the unit's weights | A candidate is one small layer trained full-batch, the case such methods suit | Low to medium: a closure-style step |
| Population search | Evolutionary search over a candidate's weights (Deng, Li and Wei 2023) | Needs no gradient, so it would allow non-differentiable objectives | High: a different training loop |

Not a candidate setting, and out of scope: Treadgold and Gedeon's CasPer trains the whole network with progressive RPROP and freezes nothing, which is another architecture. Choosing the winner on validation error is a selection rule, not an objective, and Prechelt reports that it rarely helped.

## 7. Everywhere a selector must travel

`candidate_learning_rate` and `optimizer_type` were traced end to end at `2cd89ac`. A new selector follows the same path. Each row is a place that silently keeps the default if it is missed.

| Layer | What changes |
|---|---|
| Constants | Defaults and allowed values in `src/cascor_constants/` (`constants_candidates/`, and `constants_api/constants_api_defaults.py` for the API's own default) |
| The unit | `CandidateUnit__objective` and `CandidateUnit__optimizer_type` constructor arguments; `train_detailed` reads them; the result gains `objective_value`, `objective` and `optimizer_type` |
| The package copy | `juniper-cascor-model/candidate_unit/` and `cascor_constants/` are byte-compared with `src/` by `juniper-cascor-model/tests/test_drift.py`, so both change in one pull request, and juniper-cascor-model is released as 0.2.0 |
| Config | `CascadeCorrelationConfig.__init__` and `create_simple_config` |
| The network | Attributes on `CascadeCorrelationNetwork`; both places that build a unit (`_create_candidate_unit`, `_train_candidate_worker_impl`) |
| Local process pool | `_generate_candidate_tasks`: the shared-memory metadata dict, the legacy tuple and the sequential-fallback tuple, and their unpacking in `_build_candidate_inputs`. CASCOR-505 records that patience and the convergence threshold once had to be added here by hand. |
| Remote workers | `_dispatch_to_remote_workers` sends `training_params` with three keys today: `epochs`, `learning_rate`, `display_frequency`. The two selectors are added. `juniper-cascor-protocol` has no typed schema for that dict, and juniper-cascor-worker must read the new keys (§8). |
| REST models | `NetworkCreateRequest`, `TrainingParams` (`extra="forbid"`) and `TrainingParamUpdateRequest`, each as a `Literal`; the bounds-parity test covers the last two |
| Lifecycle | `updatable_keys` in `_apply_params_unlocked`, and the echo in `get_training_params` |
| WebSocket | `set_params` validates with `TrainingParamUpdateRequest` and needs no change of its own |
| Snapshots | `src/snapshots/snapshot_serializer.py` writes and restores both; a snapshot without them loads as the defaults; `test_snapshot_config_schema_drift.py` is updated |
| CLI and experiment files | `src/main.py` and the `training.params` block of `conf/experiments/*.yaml` |
| Environment | `JUNIPER_CASCOR_CANDIDATE_OBJECTIVE` and `JUNIPER_CASCOR_CANDIDATE_OPTIMIZER_TYPE` as fields of `Settings` (§8) |
| Client | juniper-cascor-client passes parameter dicts through unvalidated, so calls work unchanged. Its test double `FakeClient.update_params` keeps a list of seven keys and would drop the new ones, and its docstrings list the runtime keys. |

**When a change takes effect.** Both selectors may be changed while training runs. A change applies from the next candidate-training phase and never inside one, because the candidates of one pool must be comparable. That is the rule `optimizer_type` follows for the output pass.

## 8. Three hazards the design has to close

**A worker that does not know the selector.** juniper-cascor-worker (read at `154ca7b`, `juniper_cascor_worker/task_executor.py`) reads exactly three keys of `training_params`, each with `.get` and a default of its own, and ignores every other key. A worker of an older release therefore trains with the defaults whatever it is sent. The server would then compare covariance-trained local candidates with correlation-trained remote ones.

Recommended: every candidate result states the objective and optimizer it was trained with, and the server refuses a result that does not match what it asked for. This also catches a payload site missed in §7.

The same read shows the gap is already open for existing settings: the worker passes no patience, convergence threshold or early-stopping flag to `CandidateUnit`, so a remote candidate stops on the unit's defaults while a local one stops on the network's settings. Phase 3 closes that with the same change.

**An environment variable that changes a result without a record.** The service has no per-hyperparameter environment variable today: candidate settings arrive through `JUNIPER_CASCOR_AUTO_NETWORK` or the experiment file.

Recommended: the two variables are read at the service and CLI boundary only, as the default for a request that does not name the selector; `CandidateUnit` and juniper-cascor-model never read the environment; and the value in force is always in `GET /v1/training/params` and in every snapshot. Order of precedence: the request, then the experiment file or `JUNIPER_CASCOR_AUTO_NETWORK`, then the variable, then the constant.

**Two defaults.** The candidate learning rate already has one default in the constants (0.1) and another in the API's (0.005). Each new selector gets one default, defined once and imported by the API.

## 9. Decisions for the Overtoad

Each has a recommendation. Until ruled, the recommendation is what later documents assume, and it is tracked as provisional in the Cambium plan.

| ID | Question | Recommendation |
|---|---|---|
| M1 | The names | `candidate_objective` and `candidate_optimizer_type`, with the values of §3 |
| M2 | Does `"covariance"` sum over outputs, as the paper does, or use the best output, as the code does now? | Sum, as the paper does; add `"correlation_sum"` later to separate the two effects |
| M3 | Under a non-normalized objective, what do the thresholds mean? | `correlation_threshold` stays on the Pearson correlation; early stopping uses relative improvement |
| M4 | Where environment variables are read | At the service and CLI boundary only (§8) |
| M5 | A worker that cannot honor a selector | The result states what it used and the server refuses a mismatch (§8) |
| M6 | Which further values to build, and in what order | `"error_reduction"`, `"rprop"`, `"adam"` next; `"error_minimization"` after them; the rest on request |
| M7 | Should the paper's whole procedure be one switch? | Add quickprop to the output layer's `optimizer_type` too, and a named preset that sets the objective, both optimizers, the sigmoid activation and the pool of 8 the paper used |
| M8 | Should the API report the allowed values? | Later. canopy mirrors cascor's `Literal` lists by hand today, guarded by a drift test; an options endpoint would remove the mirror. |

## 10. Phases

| Phase | Scope | Leaves |
|---|---|---|
| 0 | This note, the canopy note, the roadmap entry, tracking in the Cambium plan | Decisions M1 to M8 put to the Overtoad |
| 1 | The unit: the objective module, the optimizer module with quickprop, the result fields; mirrored into juniper-cascor-model | juniper-cascor-model 0.2.0; the default bit-identical |
| 2 | The service: constants, config, network, local pool payloads, REST models, lifecycle, snapshots, CLI, environment variables, documents | Both selectors settable and echoed over REST and WebSocket |
| 3 | Remote workers: the payload, juniper-cascor-worker, the result check of M5 | A mixed pool cannot happen silently |
| 4 | juniper-cascor-client: the test double and the docstrings | Client tests see the new keys |
| 5 | juniper-canopy (its own note) | Display and edit |
| 6 | Cambium: `CascorCandidatePool` passes both selectors; the limits suite gains them as columns | The paper's candidate measured beside cascor's |
| 7 | The values of §6, as ruled | |

**Tests the change owes**, beyond coverage:

- The default is unchanged: fixed seed, equal weights before and after.
- `"covariance"`: the autograd gradient equals the paper's closed form for `dS/dw`, on a case with several outputs of mixed sign.
- Training and scoring use one function: a test that fails if the unit's reported value and the value its gradient follows come from different objectives.
- Quickprop: one step to the minimum of a quadratic; the growth limit holds.
- The path of §7: a selector set through REST reaches a unit in the local pool, in the sequential fallback and in a remote task, and comes back in the result.
- A benchmark, not a unit test: the paper reports two-spirals solved in 100 of 100 trials at an average of 1,700 epochs with a pool of 8. The preset of M7 is run against it and the difference reported.

## 11. A third selector: which weights a trained candidate keeps

The Overtoad directed on 2026-12-26 that a change made in juniper-cambium be brought back to `CandidateUnit` as a metaparameter, exposed in the REST API and in juniper-canopy. It is built on the path of §7, ahead of the two selectors above, whose decisions M1 to M8 stay open. Nothing in this section rules any of them.

### 11.1 Why

`CandidateUnit.train_detailed` returns a candidate's weights as they stand when training stops: after the last epoch, or at the epoch where early stopping fires. Nothing promises that those are the candidate's best weights. Correlation ascent with a fixed step can overshoot and fall back, and early stopping fires only after `candidate_patience` epochs without improvement, so a candidate that peaked and then declined is returned on the decline.

Cambium's recurrent candidate pool measured how much that matters there (`juniper-cambium/reports/2026-12-26_recurrent-pool-rounding-sensitivity/README.md`, a private repository). Near a latch a recurrent candidate's correlation rose and fell by large amounts from one epoch to the next. Which epoch happened to be last then decided the trained unit's correlation, and a perturbation the size of one rounding error in the input moved it from about 0.55 to about 0.29. Returning each candidate's best epoch instead kept the result in a narrow band. Cambium adopted that rule (its plan's P14).

cascor's static candidates are smoother. On random data at the learning rates cascor uses, every candidate's correlation rose on every epoch, so `"best"` returned exactly the last weights; only at a learning rate of 50 did they differ (§11.5). Whether it changes a result on real data is not measured. The Overtoad ruled on 2026-12-26 that `"best"` is the default and `"last"` the opt-in value that reproduces earlier results.

### 11.2 The selector

| Name | Values | Default |
|---|---|---|
| `candidate_weight_selection` | `"best"`, `"last"` | `"best"` |

- `"last"` is the behavior from before the selector, on its code path: the unit does no extra work and keeps no copies, so it trains bit-identically to an earlier release. It is how to reproduce an earlier result.
- `"best"`, the default: at each epoch the unit measures the correlation of its current weights before updating them, as it does today, and keeps a copy of the weights and bias whenever that absolute correlation is the highest seen so far. When training stops it measures the final weights once more, as today, and if the kept copy's correlation is higher it restores the copy and measures again.
- **The correlation a candidate reports is that of the weights it returns**, under both values. The pool chooses its winner on that number (`_select_best_candidates` compares absolute correlations), and the installed unit is the one that number describes.
- A tie keeps the earlier epoch: the copy is replaced only on a strictly higher value.
- Early stopping is unchanged. It still decides when training stops; the selector decides only which of the visited weights are returned.

Under `"best"` a candidate's reported correlation can only rise or stay the same against `"last"` for the same path, because the final weights are one of the candidates for "best". The path itself is the same: the selector never changes an update.

**The default is a change of behavior.** A network built without the selector no longer trains bit-identically to an earlier release whenever one of its candidates' correlation falls before training stops. §3's rule, that the default must not move, governs the two selectors above; for this one the Overtoad ruled otherwise. `"last"` gets the old results back.

### 11.3 Where it travels

The layers of §7, for this selector:

| Layer | Change |
|---|---|
| Constants | `_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION` and `_PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_OPTIONS` in `constants_candidates.py`, chained through `constants.py` as the other candidate settings are. The REST models' `Literal` repeats the two values, and a test holds them equal to the constant. |
| The unit | `CandidateUnit__weight_selection`, validated against the options in `__init__` (`None` means the default, as for the unit's other arguments) |
| The package copy | `juniper-cascor-model/candidate_unit/` and `cascor_constants/` change in the same pull request (the drift test) |
| Config, network | `CascadeCorrelationConfig.candidate_weight_selection`; the network attribute of the same name; both places that build a unit |
| Local process pool | The shared-memory metadata, the legacy tuple (a ninth element, appended) and the sequential-fallback tuple. The fallback tuple carried six elements and so dropped `candidate_patience` and `candidate_convergence_threshold` (a CASCOR-505 gap); it now carries all nine. |
| REST models | `NetworkCreateRequest`, `TrainingParams`, `TrainingParamUpdateRequest` |
| Lifecycle | `updatable_keys` and the echo in `get_training_params` |
| Snapshots | Written and restored. A snapshot without it was trained with `"last"`, the only behavior there was, and restores as `"last"`, not as the default (W7) |
| CLI | `src/main.py`'s experiment-parameter map and `SpiralProblem` |
| Environment | None (§11.4, W5) |
| Remote workers | Sent in `training_params` with both values; a pool goes remote only when every registered worker advertises its value, and a result reporting another rule is refused (§11.6) |
| Client | juniper-cascor-client's `FakeClient` key list and docstrings, in that repository |
| canopy | Its note's §11 |

**When a change takes effect.** From the next candidate-training phase, never inside one, as for the other selectors (§7).

### 11.4 Decisions, provisional

W2 is the Overtoad's ruling of 2026-12-26. The others were made for him when the work was assigned and stand until he rules otherwise.

| ID | Decision | Reason |
|---|---|---|
| W1 | The name `candidate_weight_selection`, the values `"last"` and `"best"` | Fits the other `candidate_*` settings and says what is chosen. `"best"` is meant as "highest absolute correlation", the quantity the unit maximizes today. When `candidate_objective` exists, `"best"` follows the objective the unit is trained on, which is why the name does not say "correlation". |
| W2 | **Ruled**: the default is `"best"`; `"last"` is the opt-in value that reproduces earlier results | The Overtoad, 2026-12-26. `"last"` is held bit-identical to the behavior before the selector by a fixed-seed check against `origin/main` (§11.5). |
| W3 | The reported correlation is that of the returned weights | Otherwise the pool would choose a winner on one set of weights and install another. |
| W4 | A change applies from the next candidate-training phase | §7's rule for every candidate selector |
| W5 | No environment variable | M4 is not ruled, and the service has no per-hyperparameter variable today. The selector is set by request, by the experiment file or `JUNIPER_CASCOR_AUTO_NETWORK`, and is echoed by `GET /v1/training/params` and kept in every snapshot. |
| W6 | **Superseded by W8 to W11 (§11.6).** While the selector is not `"last"`, a candidate pool is trained on local workers only, and the server logs a warning when that holds back connected remote workers. **Under the default `"best"` this means no remote worker is used.** | juniper-cascor-worker reads three keys of `training_params` and builds its unit from the published juniper-cascor-model, which lacks the argument (§8's first hazard). A remote candidate would silently keep its last weights and be compared with local candidates that kept their best. Lifting the gate needs juniper-cascor-model released with the argument, the worker reading the key, and the check of M5 (phase 3). Until then a deployment that relies on remote workers sets `"last"`. |
| W7 | A snapshot written before the selector restores as `"last"` | It was trained with `"last"`, so a resumed run keeps training the way it started. Restoring the default would make a resumed run differ from the run it continues. |

### 11.5 Tests

- `"last"` returns exactly the weights the final update left, and reports their correlation. Beside the tests, `util/ad-hoc/2026-12-26_candidate_weight_selection_last_parity.py` trains 16 fixed-seed units (four seeds, one and two outputs, with and without early stopping) from `origin/main` and from this tree under `"last"`: the digests are equal at learning rates 0.5 and 50. Under the default they are equal at 0.5 and differ at 50, the only rate at which a candidate's correlation fell.
- The default is `"best"`, and `"best"` returns the best visited epoch: a unit whose update is forced uphill for a few epochs and then downhill returns the weights it had at the top, and reports their correlation. A unit pushed downhill from the start returns its initial weights.
- A value outside the options is refused by the unit and by each REST model.
- The path: the value set on the network reaches the unit in the shared-memory payload, the legacy tuple and the sequential fallback; it is echoed by `get_training_params` after a `PATCH`; it survives a snapshot round trip.
- The remote path: §11.6.4.

### 11.6 Remote workers carry the selector

The Overtoad ruled on 2026-12-26: "Build the worker change now, release nothing until workers carry the setting." With the default `"best"`, a pool now goes to remote workers again, and a worker returns each candidate's best-epoch weights with the correlation of those weights.

#### 11.6.1 The rule: a result never carries weights chosen by another rule

Three pieces work together, and a fourth makes "no key means last" true for every worker ever published.

- **The server says which rule (W8).** `training_params` carries `candidate_weight_selection`, with both values, read from the pool's own tasks so it matches what the pool's local candidates use.
- **The worker says what it can do (W9).** At registration a worker lists, in its `capabilities`, the values its installed juniper-cascor-model applies: `["last", "best"]` when `CandidateUnit` takes the argument, `["last"]` when it does not, `[]` when no `CandidateUnit` imports. A worker that lists nothing predates the setting and is read as `["last"]`. A pool goes remote only when **every** registered worker lists its value, because service-core's coordinator gives a task to whichever worker asks and has no per-task eligibility. Otherwise the pool trains locally and the server logs a warning naming how many workers lack the value: W6's fallback, now only for fleets that need it.
- **The worker says what it did, and the server checks (W10).** A worker's result reports `candidate_weight_selection`, the rule its unit applied. The server compares it with the pool's value and drops a result that differs, so the task distributor retrains that candidate locally. A result that reports nothing came from a worker that kept the last weights. This catches what the dispatch rule cannot: a worker that registers during a round, or one that lists more than it applies.
- **A unit not told which rule keeps the last weights (W11).** `_CANDIDATE_UNIT_WEIGHT_SELECTION`, the unit constructor's own default, is `"last"`, in cascor and in the juniper-cascor-model copy. The setting's default, `"best"`, is the network's and the REST models', and the network passes it to every unit it builds, so no network trains differently. The reason is a worker already published: juniper-cascor-worker 0.7.0 builds its units without the argument and accepts any juniper-cascor-model `>=0.1.1`. If the model package shipped a unit default of `"best"`, upgrading the model alone would turn every 0.7.0 worker to best weights, under old servers too, while reporting no rule, which W10 reads as `"last"`. Measured in §11.6.4: with the unit default at `"best"`, worker 0.7.0 on the new model returns best-epoch weights for a `"last"` pool and the new server accepts them.

A new worker that is not sent the key applies `"last"` (W7's convention for a snapshot without it): a server that does not send it expects the old behavior. A worker asked for a value its model cannot apply fails the task with an error and reports no rule, so the server retrains it locally.

#### 11.6.2 Mixed versions

| Server | Worker (model) | `"best"` pool | `"last"` pool |
|---|---|---|---|
| This change | This change (new model) | Remote; matches local | Remote; matches local |
| This change | 0.7.0 (0.1.1) | Local, warning; a forced dispatch is refused by W10 | Remote; matches local |
| This change | 0.7.0 (new model) | Local, warning (it advertises nothing) | Remote; last weights by W11 |
| This change | This change (0.1.1) | Local, warning (it advertises `["last"]`) | Remote |
| juniper-cascor#836 | This change | Local (#836's gate, W6) | Remote, no key sent; the worker applies `"last"` |
| Before #836 (0.16.1) | This change | No such setting | Remote, no key sent; the worker applies `"last"` |

#### 11.6.3 Where it lives

No juniper-service-core change: the task payload passes through it unread, results are parsed by cascor's own `CascorWorkerTaskProtocol.parse_result`, and its registry already keeps each worker's `capabilities` (`WorkerRegistry.get_all_workers`, in every 0.8.x release). In cascor: `_execute_candidate_training` with `_remote_workers_without_pool_selection` (W9), `_dispatch_to_remote_workers` (W8, W10), `_pool_weight_selection`, `TaskDistributor.remote_worker_capabilities`, `TaskResult.candidate_weight_selection` with `parse_result`, and the constant (W11) in both copies. In juniper-cascor-worker (juniper-cascor-worker#261): `task_executor.execute_training_task` (reads the key, refuses what the model cannot apply, passes it explicitly, reports it), `supported_weight_selections`, the result message, and `_build_capabilities`.

#### 11.6.4 Evidence

`util/ad-hoc/2026-12-26_remote_weight_selection_e2e.py` serves cascor's app over TCP, starts a real worker process from a chosen environment, and trains one fixed-seed pool of four candidates locally, by direct remote dispatch (which bypasses W9, so W10's refusals show), and through `_execute_candidate_training` (the cascade's entry, which applies W9 and retries locally). `util/ad-hoc/2026-12-26_remote_weight_selection_e2e_matrix.bash` runs every case below but the counterfactual, which was run by setting the juniper-cascor-model copy's `_CANDIDATE_UNIT_WEIGHT_SELECTION` back to `"best"` for one run and restoring it.

The learning rate must make the rules differ without growing a weight past 100, which cascor's result check refuses for a remote result (and not for a local one). At unit input scale the rates that separate the rules (50, as §11.5 found) grow weights past 100, so the runs scale the inputs by 10 at rate 0.5, which drives the pre-activation as rate 50 does at unit scale. There `"best"` and `"last"` differ by up to 0.32 in a weight and 0.050 in correlation; the largest weight is 1.45.

| Case | Advertised | Direct remote results accepted | Through the cascade | Remote vs local |
|---|---|---|---|---|
| New server, new worker, `"best"` | `["last","best"]` | 4 of 4 | 1 task remote | equal (0.0) |
| New server, new worker, `"last"` | `["last","best"]` | 4 of 4 | 1 task remote | equal (0.0) |
| New server, worker 0.7.0 + model 0.1.1, `"best"` | absent | 0 of 4 (W10) | local only (W9) | local results equal |
| New server, worker 0.7.0 + model 0.1.1, `"last"` | absent | 4 of 4 | 1 task remote | equal (0.0) |
| New server, worker 0.7.0 + new model, `"best"` | absent | 0 of 4 | local only | local results equal |
| New server, worker 0.7.0 + new model, `"last"` | absent | 4 of 4 | 1 task remote | equal (0.0) |
| Same, with the unit default set back to `"best"` (counterfactual for W11) | absent | 4 of 4 | 1 task remote | **differ by 0.32 (best weights accepted for a `"last"` pool)** |
| #836 server, new worker, `"best"` | `["last","best"]` | 4 of 4, last weights (#836 has no W10) | local only (#836's gate) | direct differs by 0.32; cascade equal |
| #836 server, new worker, `"last"` | `["last","best"]` | 4 of 4 | 1 task remote | equal (0.0) |
| Server before #836, new worker | `["last","best"]` | 4 of 4 | 1 task remote | equal (0.0) |
| Server before #836, worker 0.7.0 + model 0.1.1 | absent | 4 of 4 | 1 task remote | equal (0.0) |

**`"last"` stays bit-identical on the remote path.** The remote weights, biases and correlations of every `"last"` case above (new and #836 servers, new and old workers, new and old models) equal, array for array, those of the server before #836 with worker 0.7.0 and model 0.1.1. The remote `"best"` arrays differ from them, as they should.

"Through the cascade" sends one task remote because local slots fill first: the task distributor sends only the overflow beyond the local capacity (one process here) to idle remote workers.

#### 11.6.4a A deployed service with workers, over REST

`util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e.py` deploys the service as `scripts/juniper-cascor.service` and the Dockerfile do (`python server.py` in `src/`, its own process, configured by environment variables) and starts each worker as the worker README does (`juniper-cascor-worker --server-url ws://…/ws/v1/workers`). Over REST only, it creates a network with `candidate_weight_selection` (or sets it by `PATCH /v1/training/params`), starts training on the route's spiral generator, and reads the final network from `GET /v1/network/topology`. Two local processes, a pool of 8, candidate learning rate 10, the GPU hidden. `…_matrix.bash` runs every case. "New worker" is juniper-cascor-worker `main` (e62c1715) on juniper-cascor-model from `main` (the 0.2.0 candidate); "old worker" is the published 0.7.0 with model 0.1.1.

| Case (each rule) | Remote tasks | Final network |
|---|---|---|
| No workers (the reference) | 0 | `"best"` and `"last"` differ |
| Two new workers; also with the rule set by PATCH | 6 of 8 per run | equals the reference, both rules |
| Old and new worker registered together | `"best"`: 0 (W9); `"last"`: 6 | equals the reference, both rules |
| Old worker alone | `"best"`: 0; `"last"`: 3 | equals the reference, both rules |
| **Control: `main` at 73864214, two new workers** | 2 | **no hidden unit, against 3 locally** |
| **Control: before #836 (bbaeda56), two old workers** | 2 | **no hidden unit, against 3 locally** |
| Before #836, no workers | 0 | equals this change's `"last"` reference |

**The run found a defect older than this setting, now fixed.** `_dispatch_to_remote_workers` rebuilt a remote result as a `CandidateUnit` left at the constructor's correlation of 0.0. `grow_network` compares the pool's best unit's `get_correlation()` with the threshold, so whenever a remote candidate won a pool, growth stopped as `below_threshold`. The rebuilt unit now carries the reported correlation, the task's uuid and its index. The two controls show the defect in `main` and in the released server with the released worker. The fix changes no local run (`main`'s local runs equal this change's).

#### 11.6.5 Decisions

The Overtoad has ruled the goal. **He accepted W11 on 2026-12-26** ("Accept W11 and cut the releases in that order: model 0.2.0, worker 0.8.0, then cascor"). That ruling names W11 alone, so **W8 to W10 stay provisional**: the mechanism was chosen for him and stands until he rules otherwise. Releasing juniper-cascor ships them as they stand; a later ruling against one changes the next release, not this one.

| ID | Decision | Reason |
|---|---|---|
| W8 (provisional) | `training_params` carries `candidate_weight_selection` with both values, from the pool's tasks | A worker never falls back to its own default for a pool that chose a value |
| W9 (provisional) | A pool goes remote only when every registered worker advertises its value; a worker that advertises nothing honors `"last"` only | The coordinator cannot route a task by capability, and adding that would need a juniper-service-core release |
| W10 (provisional) | A result reporting another rule than the pool's is dropped and retrained locally; one reporting nothing means `"last"` | Catches a worker that registers mid-round or misreports, and needs no service-core change |
| W11 (**accepted**, owner ruling 2026-12-26) | The unit constructor's own default is `"last"`; the setting's default stays `"best"` at the network, REST and canopy | Without it, worker 0.7.0 on a new model silently keeps best weights under every server. This is a second default (§8's third hazard); it decides only what a caller that does not name the setting gets, and no caller in cascor relies on it. |

#### 11.6.6 Release order

The Overtoad ruled this order on 2026-12-26 and approved these three releases:

1. **juniper-cascor-model** (next minor, 0.2.0): the unit with the setting and W11. It must not be released from a commit between juniper-cascor#836 and this change, whose unit default was `"best"`.
2. **juniper-cascor-worker** (next minor, 0.8.0), with its floor raised to `juniper-cascor-model>=0.2.0`. The worker's code works with model 0.1.1 too (it advertises `["last"]`), so the floor makes `"best"` available rather than keeping the worker correct.
3. **juniper-cascor** (next minor): server, W9 to W11. It does not depend on the worker package and may ship before or after it: until workers advertise `"best"`, a `"best"` pool trains locally, as under #836.
4. **juniper-canopy**: no change in this step; it already shows the setting.

juniper-service-core needs no release.

### 11.7 Remote workers carry the candidate patience and convergence threshold

**Why.** `candidate_patience` and `candidate_convergence_threshold` (CASCOR-505) reach every local candidate, but `training_params` never carried them, so a remote worker trained every candidate with juniper-cascor-model's defaults (50 and 0.001). A network set to other values trained its remote candidates differently from its local ones, silently.

**The mechanism is §11.6's, applied to two more values.** Decisions, all provisional (the Overtoad asked for the gap to be closed and has not ruled the mechanism):

| ID | Decision | Reason |
|---|---|---|
| C-R1 | `training_params` carries both, from the pool's tasks | As W8: a worker never falls back to its own default for a pool that set a value |
| C-R2 | A worker lists the controls it applies in a `candidate_controls` capability. A pool whose values are not the unit's defaults goes remote only when every registered worker lists both; a pool on the defaults goes to any worker | As W9. A worker that lists nothing (0.7.0) trains with the defaults, which is right for a pool that uses them, so the common case keeps every worker |
| C-R3 | A result reports the values it applied; the server drops a result whose values differ from the pool's, reading an absent value as the unit default, and the distributor retrains it locally | As W10 |
| C-R4 | A worker refuses a task with a control its `CandidateUnit` cannot take | As for the weight rule: failing beats training with other settings |

**Where it lives.** cascor: `_pool_candidate_controls`, `_controls_are_unit_defaults`, `_remote_workers_without_pool_controls`, the payload and refusal in `_dispatch_to_remote_workers`, and `TaskResult.candidate_patience` / `candidate_convergence_threshold` with `parse_result`. juniper-cascor-worker (juniper-cascor-worker#263): `CANDIDATE_CONTROLS`, `supported_candidate_controls`, `execute_training_task`, the result message, and `_build_capabilities`. No juniper-cascor-model or juniper-service-core change.

**Releases.** The server half and the worker half are independent, as in §11.6.6: until workers list `candidate_controls`, a pool off the defaults trains locally, and a pool on them keeps using every worker.

## 12. Documents the implementation updates

`docs/api/JUNIPER_CASCOR_API_REFERENCE.md`, `docs/api/API_SCHEMAS.md`, `docs/api/API_REFERENCE.md`, `docs/REFERENCE.md` (with the correction of §1), `docs/overview/CONSTANTS_GUIDE.md`, `docs/USER_MANUAL.md`, `notes/FEATURES_GUIDE.md`, `README.md` and `AGENTS.md` (the environment variable table), `CHANGELOG.md`, and `juniper-cascor-model/README.md` and `CHANGELOG.md`.

## 13. Record of changes

| Date | Version | Change |
|---|---|---|
| 2026-12-24 | 0.1.0 | First issue. |
| 2026-12-26 | 0.2.0 | §11: the third selector, `candidate_weight_selection`, with decisions W1 to W7; W2, the default `"best"`, ruled by the Overtoad. The former §11 and §12 are now §12 and §13. |
| 2026-12-26 | 0.3.0 | §11.6: remote workers carry the selector (the Overtoad's ruling of 2026-12-26), decisions W8 to W11, which supersede W6; the evidence and the release order. |
| 2026-12-26 | 0.4.0 | §11.6.5: W11 accepted by the Overtoad (owner ruling 2026-12-26), with the release order of §11.6.6; W8 to W10 stay provisional. |
| 2026-12-26 | 0.5.0 | §11.6.4a: a deployed service with real workers over REST, and the remote-correlation defect it found and its fix. |
| 2026-12-26 | 0.6.0 | §11.7: remote workers carry the candidate patience and convergence threshold, decisions C-R1 to C-R4, provisional. |
