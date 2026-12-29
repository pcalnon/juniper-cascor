# Candidate weight bound: one bound of 20 for the local and remote result checks

**Date**: 2026-12-29
**Status**: Implemented on `fix/weight-bound-20`; the bound is to be re-evaluated by further testing
**Ruling**: the Overtoad, 2026-12-29 09:28Z: "let's try setting the weight bound for cascor to 20. additional testing can evaluate the effectiveness of this bound and determine if it needs to be increased."

## 1. What changed

A trained candidate is refused when its largest |weight| or |bias| exceeds `_PROJECT_MODEL_CANDIDATE_RESULT_MAX_WEIGHT_MAGNITUDE = 20.0` (`src/cascor_constants/constants_candidates/constants_candidates.py`, mirrored in `juniper-cascor-model/cascor_constants/`, which the drift test compares). Both checks read it:

| Check | Where | Before | After |
|-------|-------|--------|-------|
| Remote result | `src/api/workers/protocol.py` `validate_tensors`, called by `shared_pool.py` `parse_result` | 100, weights only | 20, weights **and bias** |
| Local result | `CascadeCorrelationNetwork._validate_training_result` | refuse above 1000, warn above 100 | refuse above 20, warn above 10 (half the bound) |

Reading the ruling as one shared constant, read by both checks, with the remote check covering the bias as the local one does, is the Cambium thread's reading (T-01a2b1b3), not the Overtoad's words; he may correct it. The warning threshold, half the bound, is this change's choice: the old warning at 100 could never fire below a bound of 20.

## 2. Where the old bounds came from

- **Remote 100**: the concurrency plan's §12.7 threat model (V-4, training poisoning), commits `8cde48f` and `09a4c01`.
- **Local 1000**: cascor#60 (`e6d192b`, 2026-04-02, "fix: resolve critical training failure from OPT-5 SharedMemory") raised it from 100 and added the warning above 100. Neither the commit, the pull request nor its analysis notes give a reason; that fix's refused-valid-result cause (RC-3) was a correlation above 1.0, not a weight. The likeliest reading is that it was raised to stop valid results being refused, but that is an inference.

## 3. Measured: no ordinary run comes near 20

Every trained candidate's largest |weight| and |bias| was recorded by a probe (`util/ad-hoc/2026-12-29_weight_magnitude_probe/sitecustomize.py`) that wraps `CandidateUnit.train_detailed` in every process, remote workers included.

| Run | Candidates | Max \|w\| | Max \|b\| | Above 10 | Above 20 |
|-----|-----------:|----------:|----------:|---------:|---------:|
| Golden suite (`-m golden`) | 34 | 0.23 | 0.16 | 0 | 0 |
| Unit suite (`src/tests/unit`) | 89 | 0.63 | 0.23 | 0 | 0 |
| Service, spiral, REST defaults, 2 local processes | 80 | 0.33 | 0.23 | 0 | 0 |
| Service, as above plus one remote worker (worker 0.8.0, model 0.2.0); 10 candidates trained remotely | 80 | 0.33 | 0.23 | 0 | 0 |
| Direct CLI, spiral (`main.py --no-plots`; candidate learning rate 0.1, 400 epochs, pool 40), under the bound of 20 | 2480 | 2.44 | 1.75 | 0 | 0 |

The REST defaults are candidate learning rate 0.005, 50 epochs, pool 8, 10 hidden units. The deployed-service tests of 2026-12-26 (`util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e.py`), at candidate learning rate 10, recorded every weight below 10. Neither the service runs nor the CLI run logged a single elevated or refused result under the new bound.

### 3.1 The CLI run

The CLI trains candidates 20 times faster and 8 times longer than the REST defaults, so it is the likeliest ordinary run to grow large weights. It ran with this change in place, grew 62 hidden units (candidates with 2 to 63 inputs) and reached 99.5% training accuracy. The median candidate's largest |weight| or |bias| was 0.27 and the 99th percentile 2.20; the log holds no elevated or refused result.

## 4. What a refusal does to training

Measured by forcing the bound to 0.3 (`WEIGHT_PROBE_FORCE_BOUND`), just below the default runs' largest weight, so that a few candidates are refused.

- **Local**: a refused result is discarded and never counted, so `_collect_training_results` keeps waiting for it until its inactivity timeout (`_CASCADE_CORRELATION_NETWORK_RESULT_COLLECTION_INACTIVITY_TIMEOUT`, 300 s) and then returns the rest. The round then adds the best of the remaining candidates. Measured: refusal at 09:48:59, the round resumed at 09:54:00. **Each refused candidate costs a round 300 s.**
- **Remote**: `parse_result` returns `None`, and service-core requeues the task once at once; the worker retrains it to the same weights and is refused again. The round's collection gives up after its timeout (about 120 s) and the round goes on without that candidate. The task stays assigned and is reassigned every 120 s, refused each time, so **the worker leaves the pool for the rest of the run**: every later round in the measured run dispatched "0 remote (remote_workers=0)".

Both behaviors predate this change and apply at any bound; a lower bound only makes them likelier. §3 says ordinary runs never reach 20, so neither fires there. If further testing does refuse candidates, these two stalls, not the lost candidate, are the cost to weigh, and the next change is to count a refused result as a returned one (local) and not to requeue a refusal that retraining reproduces (remote).
