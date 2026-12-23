# Who should run the next thousand jobs?

**A proposal for companies that own GPUs, rent capacity, buy model calls and pay for employee AI tools.** Start with one workflow and one buying decision. Give its owner a replay of last week's peak, a costed alternative and a rule for when to revert.

At 9:00, a support agent needs a response in seconds. A finance team has a queue of documents due at noon. Both use the same internal model. The platform team can let support borrow the document workers. Procurement can buy more capacity. An application engineer can send eligible documents to a managed endpoint. An analyst already has a Claude or ChatGPT seat.

Who can tell finance **how many documents will miss noon if support borrows the workers**, and whether paying to move just those documents would be cheaper than reserving another GPU?

That is the proposed service. The repository already tests the borrowing question in simulation and measures one source of interference on hardware. The purchasing comparison below is a worked example. Provider integrations, task evaluation and customer savings still need field tests.

## 1 · Establish which choices are real

A cloud provider can schedule its fleet well. A model gateway can choose a healthy endpoint. The company still has to tell them which workloads may leave, which outcomes count and what another team loses when capacity moves. Those facts live with different owners.

```mermaid
flowchart TD
    A[One workflow with a deadline] --> B{Who performs it?}
    B -->|Employee| H[Approved workspace and human review]
    B -->|Application| C{Which routes pass data and quality rules?}
    C --> D[Owned or rented GPU replicas]
    C --> E[Approved managed model endpoints]
    C -->|None| F[Defer or escalate]
    D --> G[Replay queues, cache state and displaced jobs]
    E --> I[Measure quotas, retries, latency and charges]
    G --> J[Compare accepted results by deadline and cost]
    I --> J
    H --> J
    J --> K[Set peak policy and next renewal decision]
```

*Read down the two machine paths. Each needs different evidence. The human path joins them only when comparing finished work.*

| Resource | Decision the buyer controls | What to measure first |
|---|---|---|
| Owned GPUs | Reserve a pool, share it or defer work | Queue time, warm state, power and jobs displaced |
| Rented GPU instances | Start, extend or release a replica | Time until weights are ready, minimum billing period, network and idle time |
| Managed inference such as [Amazon Bedrock](https://aws.amazon.com/bedrock/pricing/) | Select an approved model, region and purchase option | Actual metered units, committed spend, quota errors and end-to-end latency |
| Gateway such as [OpenRouter](https://openrouter.ai/docs/guides/routing/provider-selection) | Restrict eligible providers and fallback order | Actual downstream route, failure chains and invoice line for the call |
| Claude or ChatGPT workspace | Assign seats, redesign a human task or revisit renewals | Completed cases, review time, rework and seats that can actually be removed |

Count each call once even when the gateway and provider both log it. A seat belongs to a person. [ChatGPT and API billing are separate](https://help.openai.com/en/articles/9039756-billing-settings-in-chatgpt-vs-platform). Keep employee workflows in their approved tools and compare them using the same acceptance rubric only where the tasks match.

**Eligibility precedes price.** For each workload, record permitted data destinations, model and revision, context limit, tool semantics, required quality, deadline and fallback permissions. Check every fallback. If the only qualified route is saturated, expose the shortfall. A cheaper endpoint that cannot pass the evaluation contributes zero usable capacity.

## 2 · Find out who pays when a GPU is shared

The [public trace replay](UPSTREAM_COMPARISON.md) compresses ten agent sessions into a burst and adds synthetic document jobs. An agent turn can include several calls and pauses for tools. The simulator counts a turn once. It can check timing, but the trace has no correctness labels.

![On light traffic borrowing completes 37 of 44 on time versus 36 shared. On heavy traffic fixed pools complete 121 of 152 versus 56 with borrowing.](evidence/pools.svg)

**Read the gap between borrowing and ordinary sharing first.** In the light case borrowing buys one additional on-time completion. It changes the mix from 24 agent turns and 12 documents to 26 and 11. A customer requiring all 12 documents on time would choose sharing over borrowing.

Now compare borrowing with isolation in the heavy case. Fixed pools finish 2 agent turns and 119 documents on time. Borrowing gets 7 and 49. **Five more agent turns cost 70 timely documents.** If each timely document is worth one unit, an extra agent turn must be worth more than 14 units for that swap to pay. Even then, ordinary sharing delivers 8 and 51, beating borrowing on both counts in this window. A hard floor of 90% timely documents leaves only isolation among the four policies.

That is the procurement signal. If two teams have binding deadlines and no allocation satisfies both, measure the smallest eligible overflow purchase that closes the gap. If simple sharing already meets both, keep it.

[Inspect the class counts](evidence/sweep.csv) · [Study the full trade-off on plate 6](evidence/plates/plate-6.png)

## 3 · Why a CPU can answer part of the question

With fixed service times and known arrivals, solve the small schedule directly. Here, assigning a request changes the next batch, which changes how long every active sequence waits. That delay changes when an agent calls its next tool and which cached prefix is still resident when it returns.

[![Plate 4 walks through the event queue, worker timelines and a hand calculation. Open for full resolution.](evidence/plates/plate-4.png)](evidence/plates/plate-4.png)

*Follow one request across the clock table. A worker finishing changes the next eligible assignment. Move the tool return earlier and recompute the queue before comparing policies.*

A CPU advances a virtual clock to the next arrival, completion or return. At each decision it updates queues and cache occupancy, asks a policy for an assignment and estimates the duration of the resulting step. It can replay alternatives without generating a token. The [small clock exercise](evidence/clock_lab.py) uses serial workers. The [fleet implementation](../src/inference/) models batched execution. Both depend on the quality of the service times.

For a managed API, the equivalent input would be an observed distribution of response times, throttles and retries conditional on request shape and concurrent demand. Sample common outages across routes that share a provider. Counting those routes as independent would exaggerate failover capacity.

## 4 · Put one assumption on real hardware

Four sequences were generating tokens on a single NVIDIA L4 running Qwen2.5-3B-Instruct in BF16 with vLLM 0.11.0 in eager mode. We inserted a new prompt while those sequences were active. Processing the prompt is called prefill. The existing users wait for the mixed step to finish.

![Median synchronized step time rises from 31.10 to 77.60 ms with a 512-token prompt at 4096 context.](evidence/steps.svg)

At 4,096 tokens of context, the admission-inclusive gap exceeded the illustrative 65 ms limit in **zero of six** decode-only trials and **six of six** trials with a 512-token prompt. That gives an operator a concrete candidate to test — split long prompts into smaller chunks or keep them off a latency-sensitive worker. This measurement cannot choose a production chunk size. It excludes the network and client.

The first capture failed 52 of 84 occupancy checks. We discarded it, corrected the timing of incumbent requests and verified every corrected trial. With four warmups, 64 fit steps and 16 held-out steps, the fitted model had 3.29% median absolute percentage error. A post-hoc lookup by prompt size got **2.68%**. The held-out steps reused prompt sizes. Try unseen lengths and production graph settings before paying for a more elaborate model.

[Hardware plate](evidence/plates/plate-9.png) · [Measurement protocol](evidence/corrected/NOTES.md) · [Raw records](evidence/corrected/capture.jsonl) · [Scorer](evidence/corrected/score.py)

## 5 · Price the shortfall

**Illustrative arithmetic only.** Suppose 1,000 documents must be accepted by noon. The protected local schedule can finish 800. Exactly 200 overflow documents may leave the company. Both alternatives below are assumed to deliver 200 accepted results by noon, including rework. Replace every assumption with a timing test, evaluation and invoice before buying.

| Incremental choice | Calculation | Added cost |
|---|---|---:|
| Approved API | 220 billed attempts × $0.04 plus $1 transfer | $9.80 |
| Rented replica | 2 billed hours × $6 plus $1 setup | $13.00 |
| Borrow the local pool | No new invoice. In this example 10 other cases would miss their deadline at $2 each | $20.00 in displaced value |

The API wins this example. Its break-even price versus the rental is ($13 − $1) / 220 = **5.45 cents per attempt**. If the provider's quota allows only 180 attempts before noon, the API alone is infeasible at any price. If the rental takes too long to start, remove it too. Escalate an uncovered shortfall while the owner can still change the deadline.

Keep two accounts. For today's dispatch compare incremental cash and displaced work separately. For the next contract include hardware depreciation, power, support, idle commitments, licenses and review labor. An unused prepaid hour can be valuable capacity today. Its cost becomes avoidable only when a commitment can change.

## 6 · Test whether the recommendation survives bad information

On a second, previously visible session split, the best single fixed configuration across the sweep finished 2,141 turns on time. Choosing a configuration per burst using the exact upcoming document count got 2,245. Underestimating by 24 documents cut that to 2,154. **The apparent 4.86% advantage shrank to 0.61%.**

Those are sums across 33 simulated windows with equal weights and free configuration changes. The model uses analytical eight-H100 timings. Only 19 of 257 sessions passed the trace filter. This is a sensitivity check. An operator must beat the deployed policy using information available at dispatch, including cold starts and switching costs.

[Download the offline replay lab](evidence/Replay-lab.html) and open it locally. Change the forecast bias, then increase the value of an agent turn. Check which class pays for the change. [Plate 7](evidence/plates/plate-7.png) and the [analysis script](evidence/analyze.py) explain the totals.

## 7 · What the customer gets

Start with a platform lead, one workflow owner and the person who owns the bill. Ask for a representative peak and a quiet period, a redacted event export, an invoice extract and an approved evaluation set. Keep payloads out of the event export. Join attempts to a task ID so retries add spend without inflating completions.

| Deliverable | Decision it enables | Stop condition |
|---|---|---|
| Eligibility table signed by the workflow owner | Which jobs can move and which must stay | No qualified alternate route |
| Replay reconciled to observed queues and invoices | Whether the proposed change beats the incumbent on unseen windows | Prediction uncertainty covers the gain |
| Shadow recommendation with rejected alternatives and reasons | Whether to canary one workload with a capped budget | Quality, deadline or residency checks fail |
| Renewal memo showing avoidable spend and remaining shortfalls | Whether to buy, retain or release capacity | No contract or operating decision changes |

For a canary, use matched windows or separate pools so traffic in one arm cannot silently slow the other. Track accepted on-time tasks per class, spend per accepted task, failed attempts and tail latency. Stop on a policy violation. Restore the incumbent if a protected class falls below its agreed floor. Include failed, late and retried work in spend.

**The next hardware decision** is the [OUTSCALE pilot](OUTSCALE_PILOT.md). It requests four H100-hours to calibrate and eight more conditionally to compare two replicas. In parallel, an enterprise pilot can start read-only with a single approved API and the existing deployment. Neither requires giving a new router production authority.

**What exists today** — the simulator, public-trace replay, 292 policy runs, L4 measurements and [nine-plate field manual](evidence/README.md). The work to fund is a comparison against a real company's incumbent with quality labels, contracted prices and an enforceable rollback. A recommendation to keep the current setup is a valid result.
