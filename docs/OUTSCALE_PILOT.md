# Can two inference replicas carry a larger peak?

**Decision for OUTSCALE AI and ML**  
Reserve one H100 for four hours in isolated development. If the first run passes the checks below, reserve two H100s together for four more hours. The first window tests our predictions. The second tests whether routing improves service. No production credentials or customer prompts are needed.

**Deliverable**  
A replayable comparison showing the highest load each policy sustains, when borrowing hurts the lending pool, and the cost per thousand on-time turns. If simple sharing wins, keep it and document where the extra scheduling logic failed.

## Why test this?

In the [held-out public-trace simulation](UPSTREAM_COMPARISON.md), fixed pools finished 14 of 44 turns on time at an uneven peak. Sharing got to 36. Cost-aware borrowing got to 37. The stronger reason to test borrowing is the modeled drop in p99 time to first token (TTFT) from 46.1 to 16.3 seconds versus sharing. With heavy competing traffic, fixed pools finished 121 of 152 turns on time and borrowing finished 56.

These results use an uncalibrated eight-GPU model, compressed arrivals, capped tool waits and synthetic background jobs. Only 19 of 257 sessions fit the 32k filter. The trace cannot establish answer quality. The two-replica test checks whether the direction survives on hardware. It cannot verify the eight-GPU numbers or represent the excluded long contexts.

## Resource request

| Window | Requested instance | Wall time | GPU-hours | Estimated compute |
|---|---|---:|---:|---:|
| A · engine and profiling | inference7-h100.medium, 16 vCores, 128 GiB | 4 h | 4 | €21.31 |
| B · routing, conditional | inference7-h100.large, 32 vCores, 256 GiB | 4 h | 8 | €42.62 |
| Total if both run | | 8 h | 12 | €63.94 |

Planning estimate on 17 December 2026. [VM specifications](https://docs.outscale.com/en/userguide/VM-Types.html) and [public eu-west-2 rates](https://fr.outscale.com/tarifs/) give €4 per H100-hour, €0.043 per highest-performance v7 core-hour and €0.005 per GiB-hour using component pricing. One hour of A costs 4 + 16 × 0.043 + 128 × 0.005 = €5.328. B costs twice that. Total uses unrounded rates. Confirm flavor price, availability, billing terms and quota before booking. Excludes disk, network, taxes, engineering and any separate load host. Request a €100 infrastructure allowance with timed shutdown. No resources have been provisioned.

- **Access** — Linux shell, approved CUDA container and model weights, about 150 GB working disk, local streaming and metrics access, permission to instrument the test worker and export redacted timings. Reserve CPU cores for load generation and measure dispatch lag.
- **Profiling** — Request CUDA tracing for this job and ask whether performance counters are available. If restricted, deliver the timeline and flag kernel bandwidth as unknown.
- **People** — Allow 3–5 engineering days for the harness, dry run, measurement and analysis, plus a platform contact for provisioning and a service owner to set deadlines and failure limits. This assumes an approved image and weights. Book GPU time after the dry run.
- **Limited access** — A streaming endpoint supports timing and failure measurements. An L40 can test a smaller model if it fits. Neither supplies H100 step measurements. Two independent replicas on one host suffice for request placement. Cross-node transfer and distributed prefill/decode need a separate network experiment.

## What the published measurements justify

| Question | Observed result | Testable implication for this pilot |
|---|---|---|
| Can a simulator recover the load at which service degrades? | [DistServe, OSDI 2024, Table 2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=13) reports vLLM meeting both latency objectives on 97.0% of requests at 1 req/s and 65.5% at 1.5 req/s. Its simulator predicted 96.8% and 65.1%. The [conference slides, pp. 19–20](https://www.usenix.org/system/files/osdi24_slides-zhong-yinmin.pdf#page=19) describe a 32-A100 testbed and a 90% attainment threshold. | Sweep offered load on both sides of the threshold. Compare held-out attainment in percentage points and sustainable arrival rate per GPU. Agreement on this metric says little about individual p99 errors or a different model. |
| When is keeping a warm prefix worth waiting for? | [Preble, Figs. 3 and 5, §4.4](https://arxiv.org/pdf/2407.00023#page=9) includes two- and four-A6000 runs. In its four-GPU tool workload with Zipf exponent 1.1, rebalancing improved tail latency, while the final local priority change helped p99 alone. The [authors’ implementation overview](https://mlsys.wuklab.io/posts/preble/) details the cost of waiting, eviction and execution. | Use two independent replicas for the smallest routing experiment. Hold batching fixed, vary prefix skew, and compare to the shortest queue with caching enabled. Record actual reused tokens, queue time and preemptions. The paper changes several scheduler components. |
| Does the choice of baseline change the business case? | [Agentix, NSDI 2026, §6 and Fig. 12](https://www.usenix.org/system/files/nsdi26-luo.pdf#page=11) reports 5× the program throughput of plain vLLM on LATS at matched token latency, falling to 2× against optimized vLLM. This used vLLM 0.6.1 and changes across the serving stack. | Count each completed program once across calls and retries. Compare with a tuned current engine on the same equipment and check full-turn deadlines and task success separately. |

These studies support the choice of controls and measurements. Their speedups do not enter the savings estimate.

[BLIS](https://inference-sim.github.io/inference-sim/0.16/blog/2026/08/06/what-weve-learned-about-modeling-llm-latency/) reports 6.7% median error for mean end-to-end latency across 36 held-out experiments, rising to 29% for p99 TTFT. Score each metric separately. Compare to BLIS on the same inputs before extending the local model.

[NVIDIA's retail workload](https://developer.nvidia.com/blog/serve-more-shoppers-at-once-scale-your-retail-ai-assistant-with-nvidia-nemotron) reached about 5.4 versus 3.2 requests/s with caching enabled versus disabled on four H100s at concurrency 64. [vLLM's caching guide](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) explains why the gain depends on identical prefixes and prefill work. Include a decode-heavy control.

## A · Can the simulator predict a new burst?

1. Pin engine image, model and tokenizer revisions, driver, dtype, context limit and batching flags. Start with one approved 7–8B BF16 model, TP=1. Record GPU SKU, KV allocation, bytes per token and block size. Replace the eight-GPU example profile with the observed one-GPU layout. Keep prompt and output contents out of logs.
2. Warm up until graph capture and allocation settle. Run two prefix distributions (shared and unique) × caching on/off × three offered rates (below, near and above saturation from a short ramp). Match token lengths and seeded arrivals within pairs. Reset cache state and repeat the declared warmup. Randomize order in three blocks. At two minutes per cell this is 72 minutes of timed load. Use remaining time for startup, resets, a long-output control, calibration and diagnostics.
3. Fit only on a separate calibration burst with varied prefill, decode and context lengths. Verify full rank of the five-column design and inspect residuals by workload. Freeze coefficients before opening the test burst. Follow the [capture contract](LIVE_CALIBRATION_HANDOFF.md). The [local fitter](../src/inference/calibration.py) needs per-step features.
4. Record offered and achieved rates, cache hit tokens / queried tokens, queue delays, preemptions, failures, TTFT, inter-token latency and on-time turns. Distinguish streaming chunk gaps from token timings when events contain multiple tokens. Compare live and predicted p50/p95 TTFT and throughput on disjoint sessions. Show absolute percentage error for each cell, sample counts and uncertainty. Keep p99 descriptive on small samples.
5. Repeat a short segment under [Nsight Systems with vLLM](https://docs.vllm.ai/en/latest/contributing/profiling/). Locate idle gaps, copies and prefill/decode overlap. If a kernel dominates and counters are available, inspect DRAM throughput, occupancy and memory traffic in [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/). Use unprofiled runs for benchmark timings.

**Proposed gate for B** — Require reproducible traffic, no client bottleneck, measurable queue pressure and spare capacity on an eligible lender. For simulator-led selection, require median absolute percentage error across held-out cells ≤10% separately for throughput, p50 TTFT and p95 TTFT, plus correct direction for meaningful cache effects. Investigate misses before using the simulator for sizing. Stop if no traffic can move between pools.

## B · Does borrowing beat the best simple policy?

Run one independent vLLM worker per GPU with the same weights, limits and cache settings. Keep both GPUs allocated for every arm. Route whole requests without moving KV. Enforce tenant and model eligibility first.

- Compare fixed pools, a shared queue with least-loaded dispatch, naive overflow and cost-aware borrowing. Include the deployed policy if different. Tune only on development traffic.
- Test normal demand, asymmetric peak, both pools busy and a warm-prefix case. Four policies × four regimes × three paired repeats × two minutes = 96 minutes. Use remaining time to bracket the highest sustainable rate for the best two. If runs cannot drain, reduce coverage and report omissions.
- Preserve dependencies and tool waits. Match external turn arrivals across arms. Count retries once per user turn. Include queueing, timeouts and rejected work. Report both pools separately over the same window. Use an answer checker for quality claims. Public traces support on-time counts only.
- Agree service thresholds before running. As a proposed screen, advance only for ≥10% more on-time turns per allocated GPU-hour against the best eligible simple policy at peak, with no lender SLO breach or quality regression. Show every paired difference. Three blocks screen for signal. Confirm on independent peak windows with a paired interval excluding zero before recommending deployment. A tail-only improvement warrants a separate latency decision.

## What would change a purchase?

For independent replicas, divide peak turns/s by measured sustainable turns/s per replica at agreed service limits and round up. Apply the same resilience reserve to both policies and replay the rounded fleet. Recheck isolation, memory fit and failover.

**Illustrative arithmetic** — At 15 turns/s, 2 turns/s per replica requires 8 replicas. A 10% gain to 2.2 requires 7. At 16 turns/s both require 8. One genuinely avoidable H100 for 2,000 hours at €4/hour is €8,000 of GPU list value. If the commitment stays fixed, record reusable hours and the work that consumes them. Count cash savings only against a cancellable charge or a documented deferred purchase.

Ask the operator for aggregate arrivals, token lengths, prefix reuse, pool eligibility, busy hours, rejections and queue delays across representative peaks. Ask finance for marginal rates, commitment dates and operating costs. Report total allocated cost × 1,000 / on-time turns and annual avoidable spend less incremental operating cost. Keep capacity, revenue and cash savings separate.

## Evidence to return

Save the pinned manifest, trace hashes, per-request outcomes, step samples, profiler summaries, policy configurations and paired results including failures. Preserve raw telemetry privately. Publish only cleared aggregates and replayable public inputs. The repository provides the CPU experiments and calibration fitter. Live worker instrumentation, the online router and end-to-end validation still need implementation and a dry run.
