# Enclaved LLM Training E2E SaaS — Business Model Design

**Status:** Draft, pending user review
**Date:** 2026-07-24
**Author:** design session with Claude, following the heretic-coder-pipeline SFT run's operational incidents as direct source material

## Executive summary

Productize the orchestration + monitoring + verification discipline built for
`heretic-coder-pipeline` into a SaaS that runs LLM fine-tuning pipelines
**inside the customer's own cloud account** ("bring-your-own-cloud", BYOC),
sold to regulated enterprises who cannot send proprietary or sensitive data to
a third-party fine-tuning API. The wedge is not "we have GPUs" — that's
commodity — it's "every claim about the resulting model is independently
verified and immutably logged," backed by the exact incidents this session
produced: a broken host detected and excluded, a train/eval prompt-format
mismatch found and fixed, a silently-overridden safety default caught before
it burned another 25-hour run, and a compression technique that looked good
on paper and was empirically shown not to work before it shipped.

## Problem

Regulated enterprises (healthcare, finance, government, legal) want to
fine-tune LLMs on their own proprietary/sensitive data, but:

- Hosted fine-tuning APIs (OpenAI, Anthropic, Azure OpenAI, Bedrock
  customization) process that data on the vendor's shared managed
  infrastructure — an unacceptable trust boundary for compliance teams even
  when the vendor's contractual terms say the data isn't retained.
- Building an in-house training pipeline (provisioning, orchestration, live
  monitoring, cost control, eval-gated publishing) from scratch is a real
  multi-week engineering investment — this session alone spent ~24 hours and
  eight relaunch attempts finding and fixing infra and training-pipeline bugs
  before a single run finished cleanly.
- Existing "confidential AI" infra vendors sell compute-level trust
  (attestation, enclaves) but not pipeline-level trust — they don't tell you
  *why* a training run failed, whether the resulting model is actually good,
  or catch the kind of silent regressions this session found.

## Value proposition

**"Fine-tune inside your own cloud, with every claim about the result
independently verified."**

Two pillars, sold together:

1. **Data sovereignty (BYOC):** the control plane orchestrates; the customer's
   own AWS/GCP/Azure account is where compute actually runs and data actually
   lives. We never hold their data or trained weights.
2. **Verified rigor:** every run produces a signed, immutable audit record —
   what was checked, against what thresholds, with what result — and the
   platform actively hunts for the failure modes that quietly produce a
   plausible-looking but broken model (train/eval format mismatches, silently
   overridden config defaults, undertrained runs from unaccounted-for step
   math, compression/efficiency tricks that don't hold up under test).

## Target customer (ICP)

Primary: regulated enterprises (healthcare, finance, gov, legal) with an
internal ML/platform team and existing cloud spend authority, but a
compliance function that blocks sending proprietary/PII data to third-party
fine-tuning APIs.

- **Technical buyer:** ML platform lead / infra engineer.
- **Economic buyer:** CISO/compliance function jointly with engineering VP —
  a two-sided sale, since the pitch is technical capability AND compliance
  posture.

Explicitly **not** targeting, at least for v1: self-serve AI-native startups
(different pricing/sales motion — see "Sequencing" under Risks) or a specific
vertical (healthcare-only, etc.) — that's a v2+ decision once there's real
customer data to decide with.

## Product architecture

Generalizes the actual code shipped and hardened in this session — this is
not a clean-slate design, it's a productization plan for working code.

| Component | Tonight's implementation | Productization needed |
|---|---|---|
| Control plane (provision/deploy/poll) | `stage2/controller.py` — Vast.ai-only, single-tenant, single-user local process | Extract a `CloudProvider` interface (`provision`, `deploy_and_launch`, `poll_until_done`); implement AWS first (most regulated enterprises are already there), keep Vast.ai as a cheap dev/test tier. Multi-tenant control plane, customer-scoped. |
| Customer-side execution boundary | SSH keys + `send_dir`/`scp` directly from the controller's machine | Thin **credential broker**: customer grants a scoped IAM role/API key that lets the control plane provision *in their account*; the control plane never sees raw customer data, only orchestrates. This is the actual trust boundary and the thing compliance will audit. |
| Live monitoring | `dashboard.py` — single-process `http.server`, webhook push + SSE, one pipeline hardcoded | Becomes the multi-tenant customer console. Webhook/SSE architecture carries over directly; needs per-tenant auth and data isolation. |
| Verdict/audit layer | `shared/verdict.py` + `Status.write()` webhook push (bug found and fixed tonight: error text was being dropped on persistence — fixed to persist immediately from both the SSH-poll and webhook paths) | This IS the compliance artifact. Add cryptographic signing + retention policy per the customer's compliance regime (HIPAA/SOC2/etc.), make it customer-exportable. |
| Cost-safety | `box_watcher.py` — polls and auto-stops on done/crash | Generalize per-cloud (AWS billing APIs, GCP billing, etc.), sell as a real feature line ("runaway spend protection"), not just internal ops hygiene. |
| Root-cause diagnosis | Manual, this session (bad-host detection, packing/masking empirical verification, tool-schema mismatch discovery, stale hardcoded-default catch) | This is the hardest thing to productize and the biggest moat if done well — a library of known failure signatures (bad host despite API saying "running", undertraining from step-math errors when packing toggles, train/eval format mismatches) that the platform checks automatically instead of requiring a human to notice, as happened tonight. |

## API layer

REST, versioned (`/v1/`), additive-only changes preferred — enterprise
customers on annual contracts do not tolerate breaking API changes. All
resources scoped to an org (tenant); auth via API key or OAuth2
client-credentials per org.

**Resources:**

- **Credentials** — a registered BYOC connection (scoped IAM role ARN or
  cloud API key). Write-once: the secret is never returned in plaintext after
  creation, only a redacted reference + a connection-health status.
  - `POST /v1/credentials` — register a new cloud credential.
  - `GET /v1/credentials` — list (redacted).
  - `DELETE /v1/credentials/{id}` — revoke.
- **Runs** — one pipeline execution (mirrors `stage2/run_stage2.py`'s
  lifecycle: `preparing_data` → `training` → `evaluating` → `done`).
  - `POST /v1/runs` — start a run: `{model, family, credential_id, cloud,
    region, stage_config}` where `stage_config` mirrors today's env-var knobs
    (max_steps/epochs, packing on/off, dataset sources, hf_repo target).
    **Requires an idempotency key** — this session hit exactly the failure
    idempotency keys prevent (a controller retry could double-provision an
    instance instead of reusing the existing labeled one); make it a
    first-class API contract requirement, not an internal implementation
    detail.
  - `GET /v1/runs/{id}` — current status: stage, step, loss, metrics,
    verdict, error (mirrors today's `status.json` shape exactly).
  - `GET /v1/runs/{id}/events` — Server-Sent Events stream for live updates
    (directly ports `dashboard.py`'s `/events` endpoint).
  - `POST /v1/runs/{id}/cancel` — stop a run; triggers the cost-safety
    watcher's stop path.
  - `GET /v1/runs` — list/paginate, filterable by stage/verdict/date.
- **Verdicts** — the signed audit record for a completed run: metrics,
  thresholds, pass/fail, error text (if any), timestamps, and the software
  provenance hash (Nix flake lock / store path signature — see Compliance
  architecture). Read-only, immutable once written.
  - `GET /v1/runs/{id}/verdict`
  - `GET /v1/runs/{id}/verdict/export` — signed PDF/JSON for the customer's
    own compliance records.
- **Webhooks** — customer registers a URL to receive terminal-run events
  (directly generalizes the already-built `PIPELINE_WEBHOOK_URL` pattern).
  Payloads are HMAC-signed so the customer can verify authenticity — the
  "verified rigor" pillar extended to the integration layer itself, not just
  the training result.

## UI / client design system (text-only — no mockups this pass)

**Visual language:** dark-first (standard for an ops/monitoring tool,
reduces eye strain for engineers watching long-running jobs), the amber
(in-progress) → teal (done/passed) → coral (failed) semantic palette already
validated on tonight's live dashboard, mono type for data/metrics paired with
a plain sans for prose/labels (same pairing already tested tonight).

**Core screens:**
- **Run list** — table of runs, filterable by stage/verdict/date, matching
  the `GET /v1/runs` resource directly.
- **Run detail** — stage timeline, live log tail, metrics-vs-gate table;
  directly ports tonight's dashboard card layout (stage card + active-run
  panel) into a per-run permanent view rather than a single live pipeline.
- **Verdict / audit record viewer** — needs to read as an official,
  exportable compliance artifact: signature and provenance hash displayed
  prominently, one-click export, not styled like the rest of the "ops tool"
  chrome around it.
- **Credential management** — connection health check, redacted secrets,
  revoke action.
- **Org/billing** — usage against the committed-run tier (see Pricing),
  team/seat management.

**The "living" visual signature from tonight (garden growth tied to real
training progress, real-sky starfield, confetti on pass) is an opt-in
preference, not the default enterprise skin.** Compliance buyers want the
console to read as serious by default; the engineers actually watching runs
day to day can turn on the ambient/delightful version in their own settings.
Same reduced-motion and accessibility floor as tonight's dashboard (WCAG AA
contrast, keyboard navigation, `prefers-reduced-motion` respected) — some
enterprise procurement checklists require an accessibility conformance
statement (VPAT), so this isn't optional polish, it's a sales-blocking
requirement to get right from the start.

## Compliance architecture: the right tool at each layer

The compliance story isn't one silver-bullet technology — it's a stack, each
layer proven by a specific mechanism rather than asserted:

| Layer | Question it answers | Mechanism |
|---|---|---|
| Data locality | "Did our data leave our cloud account?" | BYOC architecture itself — the control plane orchestrates, execution and data stay in the customer's AWS/GCP/Azure tenancy (see Product Architecture). |
| Software provenance | "What exact software touched our data?" | Nix flakes replace `setup.sh` as the box image definition — reproducible, content-addressed builds close the exact bug class hit this session (`CUDA_HOME does not exist` from an environment-drift dependency install), and Nix's binary-cache signing gives a cryptographically verifiable record of the exact build that ran, not just a claim of one. **Scoped correctly:** this signs build artifacts, not "the cloud provider" — cloud-specific provisioning (AWS/GCP/Azure APIs, or a Nix deployment tool like `colmena`/`morph`/`terraform-nixos` as a starting point, not a solved abstraction) remains its own layer of real engineering work. |
| Run outcome | "What was checked, and did it pass?" | The verdict/audit layer (`shared/verdict.py` + signed status records) — see Product Architecture and pillar 2 of the moat. |
| Runaway cost | "Can this silently keep billing us?" | Cost-safety watcher, generalized per-cloud (see Product Architecture). |

No single layer claims to solve compliance on its own — each is a specific,
falsifiable guarantee (BYOC's is architectural, Nix's is cryptographic, the
verdict layer's is an audit trail, the watcher's is a billing cap), stacked
rather than substituted for each other. This mirrors how this session actually
worked: no single fix or check was assumed sufficient on its own — the
tool-schema fix was verified against the eval's own numbers moving, the
packing/masking question was resolved with an actual gradient-flow test, not
a plausible-sounding assumption.

## Pricing & packaging

**Usage-based per pipeline run, tiered by base-model size bucket**
(e.g. <10B / 10-70B / 70B+), bundled into annual committed-use contracts for
enterprise procurement (e.g., "500 runs/year included, overage billed monthly
per run at the applicable tier"). Deliberately does **not** touch the
customer's separate cloud compute bill — that stays between them and
AWS/GCP/Azure, keeping the BYOC trust story clean (we are not a markup
reseller of their GPU spend).

Size-tiered, not literally per-parameter: a continuous per-parameter formula
breaks on the exact kind of model this pipeline already trains — gpt-oss-120B
is MoE (120B total params, ~5B active per token) versus Qwen's dense 32B, and
LoRA-only training touches ~0.8% of base params as trainable. "Parameter
count" is not one clean number across the model families this pipeline
actually supports, and a disputable formula is worse than a coarse,
defensible bucket for enterprise contract negotiation.

Rejected alternatives:
- *Flat platform subscription* — cleaner for procurement but doesn't scale
  with actual usage and undercharges heavy users.
- *Continuous per-parameter pricing* — captures "bigger model, higher price"
  but is ambiguous for MoE architectures and LoRA-only training (see above),
  and gives customers a formula to dispute rather than a published tier.
- *Hybrid platform fee + success fee* — appealing incentive alignment (pay
  more when a model actually ships) but adds pricing complexity before there's
  evidence customers want it; revisit post-MVP if usage-based proves too
  unpredictable for enterprise budgeting.

## Go-to-market

Sales-led, not self-serve, matching the enterprise ICP and two-sided
buyer (technical + compliance). Land via 2-3 **design partners** (see MVP
scope) before building a general-purpose console — extract pricing,
onboarding friction, and the real list of cloud-specific failure modes from
those engagements before generalizing.

**Support & sales channel:** a dedicated Slack Connect channel per
interested/active customer, shared between their team and our sales +
solutions engineering. No separate ticketing tool for MVP — matches the
high-touch, design-partner-scale motion above. Known limitation, not a v1
concern: this doesn't scale past a handful of concurrent customers; revisit
with a proper support/ticketing tool once past the design-partner phase.

## Competitive differentiation / moat

Not defensible on infrastructure alone — BYOC and confidential-compute claims
are increasingly table stakes among "enclave AI" vendors. The moat is the
verification discipline, demonstrated (not asserted) by this session's actual
incident log:

1. A Vast.ai host reported `status: success, running` via its API while SSH
   was refused for the full wait window, twice — caught by testing
   reachability, not trusting the status flag.
2. A regression (`bfcl_accuracy` 0.275, `humaneval_delta` -13.4%) was
   root-caused to a train/eval prompt-format mismatch, not assumed to be "the
   model is just bad" — fixed, and the fix's own effect was measured (bfcl
   moved to 0.375) rather than assumed.
3. A safety default (disable an unverified training-config combination) was
   fixed in one file but silently overridden by a duplicate hardcoded default
   in a second file — caught at $1.50 and 12 minutes into a relaunch, not
   after a full expensive run.
4. A "quantum-inspired" compression technique was built, unit-tested, and
   then *empirically shown not to help* before being shipped — both the
   post-hoc and train-from-scratch variants, with real numbers, not marketing
   claims.

None of this is unique algorithmically — it's operational rigor. That rigor
is exactly what a compliance-minded buyer is actually purchasing, and it's
hard to fake in a sales demo the way a data-locality checkbox is easy to
claim.

## Cost structure & unit economics (rough, pre-design-partner)

- **COGS:** near-zero marginal compute cost (customer pays their own cloud
  bill) — the SaaS's own cost is control-plane hosting, monitoring
  infrastructure, and support engineering time. This is a much better margin
  profile than a compute-reselling model, at the cost of a harder pricing
  conversation (see Pricing).
- **Biggest cost driver:** support engineering for cloud-specific failure
  modes (AWS quota limits, spot interruption patterns, IAM misconfigurations)
  — directly analogous to the Vast.ai-specific incidents this session hit,
  and should be budgeted for explicitly per new cloud provider added.

## Risks & open questions

1. **BYOC support burden.** Every customer's cloud account has its own quirks
   (quota limits, IAM policy drift, regional capacity). Tonight's incidents
   were all Vast.ai-specific; AWS/GCP/Azure will have their own failure
   modes that don't transfer. Budget real engineering time per new cloud
   integration, don't assume the `CloudProvider` abstraction alone solves it.
2. **Usage-based pricing vs. enterprise procurement.** Usage-based billing is
   a harder budget conversation for enterprise finance than a flat license.
   Committed-use bundling mitigates this but needs validation with real
   design partners before assuming it works.
3. **SOC2 timeline gates sales.** SOC2 Type II takes 6-12 months. Need an
   interim trust story (SOC2 Type I in progress + the BYOC architecture
   itself as the argument: "we structurally cannot access your data,
   independent of our own certification status").
4. **Sequencing question, deliberately deferred:** should the platform later
   expand to a self-serve AI-native-startup tier (lower ACV, faster sales
   cycle, hardens the product faster) once the enterprise motion is proven?
   Not a v1 decision — revisit after design partners.

## MVP scope

- **One cloud:** AWS only.
- **One pipeline stage:** SFT (the stage actually hardened this session,
  through eight relaunch attempts and the incidents cataloged above) — not
  the full heretic → SFT → RFT → RLVR chain.
- **Manual onboarding:** no self-serve console; onboard 2-3 design-partner
  customers by hand to validate pricing, the credential-broker trust
  boundary, and AWS-specific failure modes before generalizing.
- **Audit layer:** ship the signed verdict record from day one — it's the
  core differentiator and is largely already built (`shared/verdict.py` +
  the webhook-persistence fix from this session).

## Success metrics for MVP

- 2-3 signed design-partner agreements.
- At least one design partner completes a full SFT run end-to-end with zero
  manual intervention from the platform team.
- At least one real (not synthetic) AWS-specific failure mode discovered and
  handled, mirroring the Vast.ai incidents this session catalogued.
