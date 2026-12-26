# Constraint-Aware Adaptive Robot for Pediatric Radiotherapy

A phase-aware ROS 2 control architecture for the Toyota Human Support Robot (HSR),
built so a socially assistive robot can stay with a child during radiotherapy and
stop deterministically the moment the treatment beam fires.

M.S. Robotics thesis, Northeastern University (RIVeR Lab), April 2026.
Advisor: Dr. Taskin Padir.

Full thesis: [docs/thesis.pdf](docs/thesis.pdf)

![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-blue)
![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)
![Hard stop 27.9 ms](https://img.shields.io/badge/hard%20stop-27.9%20ms-brightgreen)
![License MIT](https://img.shields.io/badge/license-MIT-lightgrey)

---

## The problem

Pediatric radiotherapy needs sub-millimetre stillness across 25–30 sessions, and
roughly a third of children over three are sedated daily to achieve it. A social
robot can reduce the anxiety that makes stillness hard — but any speech or motion
during beam delivery risks startling the patient and compromising the treatment.

So the robot has to be socially engaging *and* provably silent on demand. The hard
part is that the conversational layer runs on an LLM with variable, network-dependent
latency, which cannot provide a timing guarantee.

**The approach:** decouple reasoning from safety. The LLM pipeline is treated as a
privileged but interruptible process; cessation is enforced below it, at the OS level.

## Requirements

| | Requirement | Result |
|---|---|---|
| R1 | All output channels transition together per clinical phase | Verified |
| R2 | All multimodal output stops within 100 ms of `BEAM_ON` | **27.9 ms mean**, 48.9 ms max, 0 violations in 100 cycles |
| R3 | Interaction resumes within 500 ms of `POST_BEAM` | 403 ms (mic), 407 ms (TTS) — partial, see limitations |
| R4 | Expressive motion bounded per phase, goals cancelled atomically | Verified |

## Architecture

The clinical workflow is modelled as four phases published on `/clinical_phase`:

| Phase | Speech | Mic | Gestures | LLM | Risk |
|---|---|---|---|---|---|
| `SETUP` | nominal (rate 185) | open | high | enabled | low |
| `IMMOBILIZATION` | suppressed (rate 155) | open | low | disabled | moderate |
| `BEAM_ON` | terminated | closed | none | blocked | critical |
| `POST_BEAM` | nominal (rate 175) | open | medium | enabled | low |

Four concurrent layers inside a single multi-threaded node:

- **Safety enforcement** — the hard stop, bypassing the inference pipeline entirely
- **Interaction gating** — pre-inference state check plus token-stream interception
- **Social modulation** — prosody, gesture amplitude and persona per phase
- **Memory** — 384-dim `all-MiniLM-L6-v2` embeddings, top-k cosine retrieval

![System architecture](docs/images/architecture.png)

### The hard stop

`_hard_stop()` in `llm_convo.py`. Order matters — `pkill espeak` is the first
statement, so audio dies before anything else is attempted:

1. `pkill espeak` — kernel-level SIGTERM, clearing hardware audio buffers
2. ASR lockout (`_asr_ignore_until = now + 5s`)
3. `_beam_lock = True`, blocking every output path
4. Bargein flag set, streaming TTS loops killed
5. ASR queue drained
6. Zero-velocity `Twist()` to the omni base
7. `cancel_goal_async()` on head and arm trajectory goals
8. Latency computed from the phase-receipt timestamp, appended to `hard_stop_log.jsonl`

**Why OS-level rather than `engine.stop()`:** API-level stops wait for internal audio
buffers to drain, which measured 2–3 seconds. That is 20–30× over the safety budget.
Process termination clears the buffers outright.

**Why a `MultiThreadedExecutor`:** so the `_on_phase()` callback cannot be blocked by
a long-running inference or network call. The ability to stop is independent of how
long the robot takes to think.

**Defence in depth:** the stop kills what is running; `_beam_lock` prevents anything
new from starting. Every output path — head and arm trajectories, base driving,
`speak_once`, streaming TTS, ASR polling, idle nudges, user and assistant-initiated
turns — tests `phase == "BEAM_ON" or _beam_lock or safety_lock` before acting.

## Measurement

Sub-100 ms measurement across a distributed ROS 2 graph is unreliable — inter-process
clock skew alone can exceed 10% of the budget. All timing-critical values are therefore
recorded inside one process with `time.perf_counter()`, a monotonic high-resolution clock.

`llm_convo.py` publishes JSON timing events on `/hsr_timing`; `latency_monitor.py`
subscribes and assembles them per cycle; hard-stop latencies are written directly to
`hard_stop_log.jsonl` and merged at analysis time.

### Results (n = 100 cycles)

| Metric | Mean (ms) | Std | Min | Max | Target |
|---|---|---|---|---|---|
| SETUP → first utterance | 7.5 | 3.7 | 2.1 | 18.4 | — |
| IMMOBILIZATION → silence | 34.6 | 8.4 | 19.2 | 55.9 | < 100 |
| **BEAM_ON → hard stop** | **27.9** | **8.8** | **11.3** | **48.9** | **< 100** |
| POST_BEAM → TTS resume | 407.1 | 2.4 | 401.2 | 413.8 | < 500 |
| POST_BEAM → mic open | 403.1 | 1.4 | 399.8 | 407.2 | < 500 |

95% CI on the hard stop is ±1.7 ms. The 8.8 ms standard deviation is the determinism
floor of the architecture, dominated by `os.system()` fork overhead and OS thread
scheduling.

![Latency by phase](docs/images/latency_by_phase.png)

![Latency distribution](docs/images/latency_distribution.png)

### Baseline comparison

`llm_convo_baseline.py` is the same controller with the phase gates removed and
violation counters inserted in their place — a controlled comparison with one variable
changed. It logs every instance of speech during `BEAM_ON` to `baseline_violations.jsonl`.

The constraint-aware system records zero violations across all cycles; the baseline
violates on essentially every cycle, with speech continuing for 2–3 seconds as the
audio buffer drains.

## Repository layout

```
hsr_hri/
  llm_convo.py              main controller — 4 layers, hard stop, phase state machine
  llm_convo_baseline.py     identical system, constraints removed, violations counted
  safety_supervisor_node.py standalone supervisor: broadcasts /safety_lock, stops base
  clinical_phase_node.py    manual phase publisher for interactive testing
  run_latency_test.py       automated protocol: drives N cycles unattended
  latency_monitor.py        per-cycle timing collector, writes JSON logs
  dummy_behaviour_node.py   minimal arm + TTS node for early cancellation testing
analysis/
  plot_latency.py              per-phase latency, CIs, distributions
  plot_baseline_comparison.py  system vs baseline: violations, hard stop, summary table
docs/
  SETUP.md                  environment, install, ROS 2 interface table
  thesis.pdf                full thesis
  images/                   architecture and results figures
```

## Running it

```bash
# terminal 1 — the controller
ros2 run hsr_hri llm_convo

# terminal 2 — timing collector
ros2 run hsr_hri latency_monitor --cycles 100

# terminal 3 — automated test protocol
ros2 run hsr_hri run_latency_test --cycles 100

# afterwards
python3 analysis/plot_latency.py --log ~/.hsr_gpt_hri/logs/latency_<ts>.json
```

The test protocol deliberately injects an utterance and waits five seconds before
firing `BEAM_ON`, so the interrupt always lands while the robot is **mid-speech** —
the worst case, not the easy one. One cycle is ~22 s, so 100 cycles runs unattended
in about 37 minutes.

![Clinical cycle timeline](docs/images/cycle_timeline.png)

Requires `OPENAI_API_KEY` in the environment.

## Scope and limitations

Stated plainly, because they matter:

- **The 100-cycle validation ran in Gazebo**, with an automated controller emulating
  the clinical signals. The interaction stack runs on the physical HSR; the timing
  validation does not. Characterising real LINAC interlock I/O and the EMI profile of
  an active treatment suite is required before any clinical claim.
- **R3 is only partially met.** The robot resumes at the start of a conversational
  turn, not at the token it was interrupted on. Character-offset checkpointing would
  fix this.
- **`pkill espeak` matches by process name**, so it would terminate any espeak process
  on the machine. Acceptable for a single-robot deployment; a production version should
  track the PID.
- **Remote inference is the responsiveness bottleneck** at 3–4 s end to end. On-device
  quantized inference is the path to a conversational 500 ms target.
- No clinical outcomes were evaluated. This is a technical validation only.

## Relationship to prior work

This builds on my own earlier master's project at RIVeR Lab, the
[HSR Multimodal Interaction Stack](https://github.com/venkataraman-at/hsr_multimodal_interaction_stack) —
an emotion-aware conversational framework for pediatric radiotherapy support. That
project asked whether the robot could hold a warm, context-aware conversation with a
child. It could, but it had no notion of the treatment workflow and no way to guarantee
silence on demand, which is what precludes clinical deployment.

This thesis takes the work in a different direction: from social capability to
behavioural determinism. Inherited from the earlier stack are the Whisper ASR pipeline,
WebRTC voice activity detection, LLM integration, the ROS 2 kinematic controllers, and
the vector memory store.

New in this thesis:

- the phase-aware state machine and its behavioural profiles
- the safety enforcement layer (`_hard_stop`) and the `_beam_lock` gating across every output path
- the latency measurement infrastructure (`/hsr_timing`, `latency_monitor.py`)
- the automated experimental controller and the 100-cycle protocol
- the constraint-free baseline and the violation-counting comparison
- the post-beam resumption logic

## License

MIT — see [LICENSE](LICENSE).

## Citation

```
Venkataraman, A. (2026). Constraint-Aware Adaptive Robot for Pediatric
Radiotherapy. M.S. thesis, Khoury College of Computer Sciences,
Northeastern University.
```
