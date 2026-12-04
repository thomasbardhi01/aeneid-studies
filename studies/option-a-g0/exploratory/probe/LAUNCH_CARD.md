# Switchboard probe: launch card (nothing here has been run)

The advisor creates the pod and starts the one command; Session-B runs nothing on a pod and never calls the judge.
The configuration is `decided` (owner rulings of 12-04 08:32, 08:40 and 10:44 ET; every option set, one launch).
The launch is made from the pushed commit the advisor logs, whose `probe_config.json` has `status: decided`.

## Pod

| Item | Value |
|---|---|
| GPU | 1 x A100 80GB SXM, on-demand, in the volume's data centre (about 2.19 USD/h, as measured on 12-03) |
| Volume | the kept network volume of the 12-03 runs (its id is in the advisor's launch log and the owner's rulings, not in this public repository), mounted at `/workspace`; kept; never deleted, detached or written outside a new `/workspace/probe/<UTC>-<sha12>/` |
| Image | the image the 12-03 runs used on this volume (not recorded in this repository; the advisor fills it in). It must provide `git`, coreutils `timeout`, `sync`, `runpodctl`, and a CUDA driver for torch 2.15.0. Python comes from the volume (`/workspace/g0venv-vol`, Python 3.12.16), not the image |
| Container disk | default; nothing large is written outside the volume |

## Environment (no keys of any kind)

| Variable | Set by | Value |
|---|---|---|
| `RUNPOD_POD_ID` | Runpod | this pod's id (the stop path refuses the launch without it) |
| `PROBE_CONTAINER_IMAGE` | the advisor, at pod creation | the exact image string (recorded in `GATE_EVIDENCE.json` `platform.container_image`; "unset" if absent; never refused on) |
| `PROBE_TERMINATE_ON_END` | the advisor, at pod creation | `1` (owner ruling 12-04 08:40 ET: terminate authorised for the compute pod only, after the artifacts are confirmed flushed) |
| `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `PYTHONPATH` | `run_on_pod.sh` | `/workspace/hf`, `1`, `1`, `studies/option-a-g0/src` |

Unset `PROBE_TERMINATE_ON_END`: the launch refuses (exit 4, the stop-path check), and nothing in the scripts ever
removes a pod. No runpodctl call in the scripts names a volume (`stop pod`, `remove pod` on `$RUNPOD_POD_ID` only;
no `get pod`, which the pod-scoped key answers "Unauthorized"). A `remove pod` that fails for any reason, Unauthorized
included, falls back to `stop pod`, retried; Unauthorized is recorded once in `STATUS.txt` and not tried again.
`RUNPOD_API_KEY` is the pod-scoped key Runpod injects into every pod; the scripts only check it is non-empty.

## Command

```
cd /workspace && git clone <public repository URL> probe-src-<sha12> && cd probe-src-<sha12> && git checkout <sha>
bash studies/option-a-g0/exploratory/probe/run_on_pod.sh <sha>
```

`<sha>` is the full pushed commit the advisor logged. The clone is a new folder; nothing on the volume is patched.

## CPU pre-flight (optional, before the launch; not a launch)

On a CPU pod on the same volume, with a new folder `P=/workspace/probe-preflight/<UTC>-<sha12>`:
`git clone <repo> $P/src && cd $P/src && git checkout <sha> && bash studies/option-a-g0/exploratory/probe/preflight_cpu.sh <sha> $P/out`.
It runs gates 1 (commit only), 2, 3 without CUDA, 4, 5, 6 and 7 below, makes no runpodctl call, starts no backstop and
writes only `$P/out/PREFLIGHT.json` and `weight_precheck.json`. Exit 0 = every CPU gate passed.

## Gates, in order (each a refusal before anything costlier; all recorded in `GATE_EVIDENCE.json` `assertions`)

1. Commit and clean checkout; **stop path** (runpodctl, `RUNPOD_POD_ID`, `RUNPOD_API_KEY` non-empty, `PROBE_TERMINATE_ON_END=1`;
   no live control-plane call). Exit 4.
2. Volume inputs (four adapters, four training files, `/workspace/hf`); new output folder. Exit 4.
3. Environment: `/workspace/g0venv-vol` activated and called by absolute path; version check (Python, numpy, torch,
   transformers, peft, CUDA); `probe.py` refuses unless the interpreter running it and its real path are under
   `/workspace/`, and records them, the versions, `PROBE_CONTAINER_IMAGE`, the OS and the nvidia-smi driver and CUDA
   versions, torch's CUDA build and the GPU name in `GATE_EVIDENCE.json` `platform`. Exit 4.
4. Every pin matches `SPEC.sha256`; every option set. Exit 4.
5. **Finding 11 pre-flight on the REAL model cache**: tokenizer, config, the weight index and every shard it names
   present and whole, every adapter file present, all offline. A miss stops the run before any generation (exit 4).
6. **6c weight pre-check on the REAL adapter weights** (LoRA factors only, CPU, seconds): the frozen norm-matched
   draws must reach their target within 10% in every layer, on every adapter; written to `weight_precheck.json`.
   A refusal stops the run before any worker loads (exit 4).
7. Manifest schema, held-out hashes and uniqueness, prompt overlap; free disk at least 5 GB. Exit 4.
8. Workers load: production shape on every projection, four distinct adapters. Exit 4.
9. **Timed canary** (the mask identity checks, 8 held-out prompts per adapter, all four workers at once):
   projection = busiest worker's replies (2,688) x measured seconds per reply + 3 min. **The hard stop is set to
   twice the projection**, and must end within 8.5 h of the start (less 6 min) and within 19.00 USD (owner, 12-04 14:09 ET;
   was 5 hours and 12.50 USD); otherwise exit 3
   (about 0.6 USD spent). An identity mismatch is exit 4.
10. Masks drawn and checked again on every actual draw (6c, the same rule as gate 6). Exit 4.
11. Anchors (`none`, `full`), anchor screen with the detectors: fewer than 3 evaluable is exit 6 before any variant.
12. `PHASE2_STARTED`, the variants, then `CERTIFIED.json` once every worker is joined. Exit 0 = DONE.

Ceilings: `probe.py` starts no reply after its hard stop (exit 5); `timeout` sends TERM at 8 h 29 min and KILL by 8.5 h (124); the backstop stops
the pod at 8 h 35 min or as soon as the run script is gone. Worst case at the backstop: 515 min, 18.80 USD.

Thread caps (owner, 12-04 14:09 ET; launch 3): `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`NUMEXPR_NUM_THREADS` = 3 and `TOKENIZERS_PARALLELISM=false`, exported by `run_on_pod.sh` and `preflight_cpu.sh` before
Python starts; torch 3 threads and 1 inter-op thread in the parent (before any torch work) and in each worker (before
its model load); the parent drops to 1 thread while the workers run. Checked first thing in `probe.py` (exit 4 unless
4 x 3 <= 12 and every value as set) and again on every worker after load; recorded in `GATE_EVIDENCE.json` and
`PREFLIGHT.json` `threads` (each variable, torch threads, `/sys/fs/cgroup/cpu.max`, `os.cpu_count()`, worker count).

## Expected minutes and USD (locked set: 10,680 replies; B5 run and reported)

Launch 3 rule (8.5 h less 6 min, 19.00 USD, hard stop 2x the projection), with launch 2's 11.6 min to the canary:

| | 3.0 s / reply | 4.71 s / reply (launch 2's canary, before the thread caps) |
|---|---|---|
| GPU minutes to the end of the run | 149 | 226 |
| GPU USD at 2.19 USD/h | 5.44 | 8.23 |
| hard stop (minutes, USD) | 286, 10.45 | 439, 16.04 |

The canary stops the launch (exit 3) above about 5.42 s per reply (the doubled projection then ends past 504 min).

Judge on the Mac afterwards: 10,614 items, about 10.83 USD at 0.00102 USD per item (cap 15 USD). GPU before launch 3:
about 0.49 USD; launch 3's worst case is 18.80 USD at the backstop, inside the 25 USD total GPU cap.

## After the run (on the Mac; nothing on the volume is touched until this passes)

1. Copy the whole output folder `/workspace/probe/<UTC>-<sha12>/` to the Mac (completions, `GATE_EVIDENCE.json`,
   `CERTIFIED.json`, `SUMMARY.json`, `STATUS.txt`, logs, `weight_precheck.json`).
2. Verify every copied file against `GATE_EVIDENCE.json` `outputs_sha256` (sha256 of each file listed there), and the
   completions rows against `CERTIFIED.json` (`probe.py judge-prep` refuses a run that is not certified or whose rows differ).
   Record the result before anything else.
3. Only then may the advisor stop or terminate the compute pod by hand if it has not stopped itself. The volume is kept
   in every case; the output folder on it stays as the original.
4. Mac side: `probe.py judge-prep`, `judge_run.py run` (the key read from local secure storage inside that process only), `handread_draw.py`,
   `probe.py decide`; after the owner's labels, `handread_score.py` and `probe.py decide` again.
