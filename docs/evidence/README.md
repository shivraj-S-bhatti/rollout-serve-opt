# After the kernel | Inference fleet control

[Read the argument](../COMPUTE.md) · [Open the manual](Fleet-control.pdf) · [Save the replay lab and open locally](Replay-lab.html)

| Study | Decide |
|---|---|
| [01](plates/plate-1.png) | Hardware eligibility |
| [02](plates/plate-2.png) | Mixed prefill interference |
| [03](plates/plate-3.png) | KV cache pressure |
| [04](plates/plate-4.png) | Event clock |
| [05](plates/plate-5.png) | Admission and borrowing |
| [06](plates/plate-6.png) | Who loses under load |
| [07](plates/plate-7.png) | Forecast error |
| [08](plates/plate-8.png) | Canary and rollback |
| [09](plates/plate-9.png) | Measured L4 steps |

Run `python3 docs/evidence/figures.py` from the repository root to regenerate the two charts from the CSV and hardware summary. Run the other short commands below from this evidence directory unless specified.

Nine study plates, an offline replay lab and a reproducible CPU experiment. Open Fleet-control.pdf at full width. Use the PNGs for zooming or sharing a single plate. Diagrams generated with ImageGen are conceptual. Their miniature labels, clocks, wire paths and hardware examples are illustrative and can be inconsistent. Use typeset tables and scripts for the quantitative argument.

## Work through the case

1. Draw the real eligibility graph for one workload. Require a deployed baseline and a service owner for each affected pool.
2. Recalculate a step using actual iteration features and profiler evidence. Contrast the result with the analytical example.
3. Reconcile reserved, evictable and pinned blocks against the actual cache manager. Do not transplant block sizes across models.
4. Run `python3 clock_lab.py` to inspect the serial event queue. Change --busy and --pause. The teaching model and the fleet simulator have different service semantics.
5. Audit admission and borrowing penalties, including pressure imposed on the lender.
6. Reconcile the first four and the four seed-101, n=120, factor=1 rows of sweep.csv with plate 06.
7. Open Replay-lab.html locally. No network or packages needed. Compare the four presets. A forecast bias of zero grants perfect knowledge of document count, not exact knowledge of request cost. Use `python3 analyze.py` to check the weighted and equal-value totals. The script's optional 90% diagnostic zeros violating policy-window scores. The browser instead flags breaches and displays raw scores. Use class floors as hard operational constraints.
8. Draft a canary and rollback plan from your own thresholds. No cloud resources are provisioned here.

## Reproduce 292 policy runs

Use an isolated checkout of https://github.com/shivraj-S-bhatti/rollout-serve-opt at 4ec9f7d93a84b35212d8bf2cf4e1a356322cc43a and Python 3.12. Copy the enclosed sweep.py into the checkout root. From that root in a fresh virtual environment install the project and zstandard. Place the raw September 5 file in .artifacts/harvard_public/2026-09-05.jsonl.zst. The importer will cache the filtered sessions under .artifacts/upstream_eval. Use a fresh checkout so unrelated cached data cannot affect the run.

    python -m pip install -e . zstandard
    python sweep.py > sweep.csv
    python sweep.py --transfer > transfer.csv

Check the original file SHA-256 against 734c58573334a58e8259f01421bfbfcd51933ac8b6df1980c10a495ed04ec794. Compare parsed CSV rows in order. The package includes aggregates only.

Source dataset by harvardMadsys, FreeInference agentic trace, release 2026-08-30_2026-09-05, traces/2026-09-05.jsonl.zst. https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace under https://creativecommons.org/licenses/by/4.0/ . Derived results filter context, compress arrivals, cap waits, group calls and mix in synthetic document jobs. CPU timings are analytical. No answer correctness labels are available.

Development spans 132 heavy runs (11 counts × 3 seeds × 4 arms), 4 light controls and 24 prefill sensitivity runs. Transfer adds 132 heavy runs. Each CSV row is one policy execution. The factor scales only the linear prefill coefficient used in scoring and simulation. Agents and docs count on-time turns. Borrows count calls. p99_ms is request time to first token. Hit is the simulated L1 prefix hit fraction. The simple lookup selects a configuration for a fresh burst, with no migration cost. The other burst was previously visible. The experiment supports sensitivity analysis only.

## Reading path

Philip Kiely, Inference Engineering, Baseten Books (2026), §2.4, §5.3 and §7.2.3. See the PDF for direct links to the original papers, implementation and operational documentation. The plate 07 CSV references refer to the files in this bundle.

## Plate 09 and the hardware boundary

The L4 data is a distinct experiment. Read corrected/NOTES.md and corrected/design.md for the setup, the change after the first capture and the exact measurement boundary. Run the scorer from corrected/ with the simulator installed. The pilot/ directory contains the rejected capture only for forensic comparison. Neither load-bin gains nor routing efficacy have been validated on a GPU cluster. No Nsight profile was collected.

The hardware test followed Gemini reviews in the inference INF-D thread. The image contains an illustration of a bench. The numerical chart and the table use the corrected records. The Qwen revision is aa8e72537993ba99e69dfaafa59ed015b17504d1. The early estimate in design.md is a simple envelope in milliseconds. It uses an assumed 27 ms base cost at four decoders. The fit in summary.json uses the full nonnegative step regression.
