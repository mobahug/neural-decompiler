# Experiment 102: API map of the reusable code (read-only survey)

Survey of 2026-10-15 on branch `c004-exp102-design` at `c97b866`. No file in the repository was changed, no model was
loaded, nothing was run through a network. Pure-Python checks only: signatures via `inspect`, `ri.assert_frozen_blobs()`
(passes), Holm thresholds, `ul.load_frozen_inputs(root)` without a model (9.5 s), local ledger JSON. References are
`file:line`. "Agnostic" means the code runs unchanged on 160M (12 layers × 12 heads, d 768, d_mlp 3072, labels like
`L10.H03`). Module aliases: pm `plural_mechanism`, ri `read_intervention`, rd `readout_decompilation`, ul
`upstream_localization`, cr `cue_rotation`, rr `readout_routing`, rc `readout_calibration`, cs `cue_suppression`, ht
`head_transport`, atp `attention_patterns`, hp `head_pattern`, lc `layer_correction`, b0c `block0_completion`. All live in
`src/neural_decompiler/`. "run.py" means `experiments/101-read-component-intervention/run.py`.

## 1. Models, tokenizer, runtime, revision pins and the contract test

| API | signature and return | agnostic | notes |
|---|---|---|---|
| `models.ModelSpec` (models.py:22) | `(model_id, revision, device="cpu", dtype="float32", deterministic_algorithms=False)` | yes | `__post_init__` requires a 40-hex SHA (:34) |
| `PYTHIA_70M` / `PYTHIA_160M` (:48 / :53) | specs at `e93a9faa…` / `582159a2…` | — | `PYTHIA_160M` already exists |
| `validate_runtime(spec) -> RuntimeInfo` (:69) | CPU requires float32 | yes | |
| `seed_runtime(seed, deterministic_algorithms)` (:103) | | yes | 101 used `rd.RUNTIME_SEED` |
| `load_model(spec, loader=None)` (:128) | `TransformerBridge.boot_transformers(model_id, revision=, device=, dtype=)` → eval model | yes | raises if `config._commit_hash != spec.revision` (:146–151) or compatibility mode is on (:152) |

- The 160M cache has `snapshots/582159a2…/` (config, model.safetensors, tokenizer files) and **no `refs/` directory**.
  `load_model` passes the SHA, so the load should resolve offline (Experiment 003 did this through its own loader). Set
  `HF_HUB_OFFLINE=1`, as every 101 launcher does.
- The two `config.json` files differ only in hidden size 768, intermediate size 3072, 12 heads and 12 layers. Both have
  `max_position_embeddings` 2048, which is a false positive for any grep for "2048".
- **Tokenizer.** `src/` has no helper. run.py:91 `_load_tokenizer(spec)` calls
  `AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)`.
  `candidate_screening._assert_tokenizer_compatibility` (:775) asserts that the two pinned vocabularies and their special
  tokens are equal.
- **Runtime record.** run.py:97 `runtime_record(spec)` records device, dtype, seeds, `deterministic_algorithms` and
  `torch_num_threads`. `_check_runtime` (:429) compares it, minus the seed, with 020's explore runtime (4 threads), and
  `collect_versions()` with 020's versions (`provenance.py:176`; git state is `:193`).
- **Contract test** (`tests/test_pythia_bridge_contract.py`, 70M only). These parts must be generalized:
  - it loads `PYTHIA_70M` (:39), opted in by `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE` (:37);
  - it asserts 6 layers and 8 heads (:43–44) and the shapes 512 and 2048 (:88–93);
  - **the request tuple is indexed by position on the assumption of 8 heads**: heads `requests[3:11]` (:97), pattern
    `[11]`, MLP_POST `[12]`, neuron `[13]`, MLP_OUT `[14]`, RESID_POST `[15]` (:91–115). With 12 heads every index after
    the heads shifts by 4;
  - `ATOL = RTOL = 1e-5` (:31); NOOP is tested only at MLP_POST (:118–135).

  For 160M:
  - parameterize the spec and its expected geometry (12/12/768/3072, `parallel_attn_mlp`), and name the requests instead
    of indexing them;
  - use `components.decompose_attention` (:354) and `decompose_pythia_parallel_block` (:401; it requires
    `GPTNeoXForCausalLM` and the parallel flag);
  - add a NOOP at `RESID_PRE.L` and at one head result;
  - measure the G3 identity (next residual = x′ + Σ heads + b_O + MLP) and the G5 rows and outputs
    (`atp.ReferenceRow` against the captured `ATTN_PATTERN`; `ht.reconstruct_head_result` against the captured head
    result) on the four neutral prompts, and time each pass;
  - **give it its own opt-in variable.** `tests/conftest.py:124–125` sets `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE=1` for
    tier C, so a 160M test behind that variable would run 160M at the next tier-C gate, before authorization 0.

## 2. Frames, prompts and D

- **`pm.Frame`** (pm:114): `template_id, frame_id, prefix_ids, suffix_ids, cue_ids {"sg","pl"}, text_template,
  origin ∈ {"manifest","extension"}`.
  - The template must be one of 005's three. A coordinated frame needs exactly one suffix token (:126–136).
  - `p_c = len(prefix)` (:141) and `p_t = len(prefix) + len(suffix)` (:145). In coordinated frames `p_t = p_c + 1`,
    the last position. `prompt_ids(cue)` (:148).
- **`pm.Prompt`** (:187): `frame, cue_token_id, cue_label`; `token_ids` (:195); `key = "frame_id|cue_label|token_id"`
  (:199). The key carries **no model**.
- **`pm._build_new_frame(tokenizer, template_id, text_template, cue_ids, frame_id) -> Frame`** (:309) uses the tokenizer
  only.
  - It writes the stripped decoded cue into `{cue}`, requires the cue token exactly once, and requires the sg and pl
    prompts to share prefix and suffix.
  - It sets `origin="extension"`; an origin other than manifest or extension is rejected (:130).
- **`cs.Pool008`** (cue_suppression.py:88): `frames, frame_origin, tokens ((name, id)…), token_category, token_source,
  nouns, noun_source, reference_ids, plural_cue`.
  - `reference_prompt(frame)` (:102) is `Prompt(frame, reference_ids[template], "ref")`.
  - `token_prompt(frame, name)` (:105) is `Prompt(frame, token_id(name), name)`.
  - `rd.build_pool_020` (rd:185) returns the 020 pool: 108 frames, 279 cues, 80 nouns.
- **`rd.Confirmation020`** (rd:878) is **020's confirmation set** (18 fresh frames, 24 cues, 24 nouns), not D. Its
  prompts were "reserved" (forbidden) in 101.
- **How 101 loaded D:**
  1. `Runner._base` (run.py:205) calls `_inputs` (:200). That checks `ri.assert_frozen_blobs()`, then calls
     `ul.load_frozen_inputs(root, lock loaders, tracked)` (ul:540).
  2. `load_frozen_inputs` walks the manifest, the extension and the 006–019 confirmations and locks, then
     `rd.build_pool_020` (ul:601), `rd.load_confirmation` (:603) and `rc.verify_020_closure` (rc:183). The last one
     **needs the git-ignored `outputs/experiment-020/results.json`**, pinned by `closure.json`. The result is
     `FrozenInputs.pool` (ul:517).
  3. `_exposed_frames` (run.py:265) filters `pool.frames` by `ri.TEMPLATE` and checks that there are 36.
  4. `_calibration_schedules` (:271) maps cue ids to pool names through `pool.tokens`: 581 is `cardinal:sg`, 767
     `cardinal:pl`, 1264 `three`, 1142 `many`. Prompts come from `pool.reference_prompt(frame)` (label `ref`) and
     `pool.token_prompt(frame, name)`.
  5. The resulting keys look like `coordinated-adjective-009-1|cardinal:pl|767|PL@two` and `…|ref|581|S1`. The tag uses
     the configuration label (`@two`); the prompt label uses the pool name.
- **D** in pool order (all have `cue_ids {"sg": 581, "pl": 767}`, and `p_c` ∈ {4, 5, 6, 7}):
  - `coordinated-adjective-1`, `-2`, `-new-1`, `-new-2`, `-fresh-1`, `-fresh-2`;
  - `-009-1`, `-009-2`, `-011-1`, `-011-2`, `-012-1`, `-012-2`, `-013-1`, `-013-2`, `-014-1`, `-014-2`, `-015-1`, `-015-2`;
  - `-016-1…4`, `-017-1…4`, `-018-1…4`, `-019-1…6`.

  The scorable nouns are `pool.nouns` (80) minus `peach`, which is not single-token: 79.
- **The D1/D2 rule, computed for information** (frames sorted by the sha256 hex digest of `"102|split|"+frame_id`):
  - D1 = 017-3, 019-2, 019-6, 018-2, 009-2, 016-2, 019-4, 016-4, 013-1, 018-1, 011-1, 017-2, 019-5, fresh-1, 2, 016-1,
    014-2, 015-1;
  - D2 = the other 18. 005's dev frame `-1` falls in D2 and `-2` in D1.
- **Label pitfall.** `pm.frame_prompts` (:1041), which `pm.counterfactual_rows` and `pm.PromptCache` use, labels prompts
  `sg`/`pl`. That gives keys `frame|sg|581`, not the pool's `frame|ref|581` / `frame|cardinal:pl|767`.

## 3. Running with edits and captures

- **`pm.capture_prompt(model, prompt, sites) -> PromptRun`** (pm:786) runs one forward through `capture.run_capture`.
- **`pm.run_patched(model, prompt, replacements: {site: tensor}, sources: {site: ReplacementSource}, *, capture_sites=())
  -> PromptRun`** (:819).
  - Both always use `ATTN_SETTINGS = InstrumentationSettings(use_attn_result=True)` (:679).
  - `PromptRun` (:749) holds `logits` (**the full `[vocab]` float32 vector at `p_t`**), `slices` (`"KEY@POS"` → the
    selected tensor), and `integrity` (one record per replacement).
  - `vector(site)` (:760) flattens; for `ATTN_PATTERN` it returns `[n_heads, n_keys]`.
  - `pm.ReplacementSource` is `interventions.ReplacementSource`: DIRECT, REFERENCE, MEAN or RESAMPLE.
- **Site keys** (`pm._KEY_PATTERNS`, :685–691):

  | key | component | hook |
  |---|---|---|
  | `EMBED` | token embedding | `embed.hook_out` |
  | `L{ll}.H{hh}` | head result | `blocks.l.attn.hook_result` |
  | `L{ll}.MLP` | MLP output | `blocks.l.mlp.hook_out` |
  | `RESID_PRE.L{l}` | layer input (not zero-padded) | `blocks.l.hook_in` |
  | `RESID_POST.L{l}` | layer output | `blocks.l.hook_out` |
  | `ATTN_PATTERN.L{l}` | all heads' rows | `blocks.l.attn.hook_pattern` |

  - There is no pm key for ATTN_OUT, MLP_POST, FINAL_NORM or LOGITS. The capture layer supports them
    (components.py:145–211).
  - `pm.component_ref` (:708) and `pm.component_key` (:694) use `candidate_screening.canonical_component_id` (:1260,
    `L{:02d}.H{:02d}`).
  - `L010.H011` is rejected (verified); `L10.H11` and `RESID_PRE.L11` parse.
  - `components.resolve_component` (:121) checks layer, head and neuron against `cfg` (:128–143) and requires the hook to
    exist in the registry.
- **Checks on every replacement** (`pm._check_execution`, :798): the same component and hook, REPLACE with the declared
  source, the same shape and dtype, position equal to `(p,)`, `outside_max_abs_change == 0.0`, and
  `torch.equal(after, replacement)`. Any failure raises `IncidentError`.
  - Replacement shapes: `[1,1,d]` for residual, MLP and EMBED sites, `[1,1,1,d]` for a head.
  - The dtype must be float32 (interventions.py:270 raises otherwise).
  - A capture on an edited hook sees the post-edit value (interventions.py:226–229). That is how 101 checked G2 and G5
    landing.
- **How 101 edited** (ri:1176 `measure_frame`):
  - **Residual.** `ri.residual_replacement` (:650) builds `[1,1,d]` float32 from float64 edits, then
    `run_arm(..., replacements={("RESID_PRE.L3", p_c): x′})`.
  - **Head.** Take the plain run's `slice(("L03.H04", p_t))`, add a float64 delta, cast to float32, reshape to the
    captured shape, and replace at `("L03.H04", p_t)`.
- **Capabilities:**
  - (a) **Replace `RESID_PRE` at any layer below `n_layers` and any in-prompt position: yes.** `RESID_PRE.L{n_layers}`
    does not exist; for "after the last block" use `RESID_POST.L{n−1}`. This matters for SITE and WPT when L* = 11.
  - (b) **Replace or clamp several heads at `p_t` in one pass: yes.** `interventions._prepare` (:140) allows the same
    hook and position when the heads differ (`_subcomponent_overlaps`, :120). Items are applied in sequence, and each
    one's outside-change check is relative to the previous item. A residual edit and head clamps can share one forward
    because they use different hooks.
  - (c) **Every head's result at `p_t` in one pass: yes**, with one capture request per head on the same hook (101
    captured all 8 at `p_c`). `pm.standard_sites` (:1001) captures every head and MLP at `p_c` and `p_t`, every
    `RESID_PRE`, `RESID_POST.L{n−1}` and every `ATTN_PATTERN.L@p_t`, plus the prefix sites. On 160M that is about
    360 sites per run (362 at p_c = 5).
  - (d) **Patch a whole `RESID_PRE.L` from another run: yes, position by position.** Distinct positions of one hook do
    not overlap. The one and two prompts differ only at `p_c` and later, so patching `p_c` and `p_t` is the whole
    patch.
    - `pm.counterfactual_rows(model, cache, frame, role_sites, *, freeze=(), …)` (:1068) runs both directions.
      `aligned_patch_shift` (candidate_screening:553) / `d_full` equals MD-1's `rec_f` algebraically when the noun means
      are taken first: `stratified_recovery(rows)["overall"]["recovery"]` is `mean(d_patch)/mean(d_full)`, with a 0.25
      floor.
    - It uses the `sg`/`pl` labels and a model-free `PromptCache` (:1018) keyed by `prompt.key`.
  - (e) **All heads' attention weights: yes.** Capture `ATTN_PATTERN.L{l}@p_t` and read `vector()` as
    `[n_heads, keys]`. Attention cannot be edited: `interventions._CAPTURE_ONLY` (:107) covers ATTN_PATTERN,
    FINAL_NORM and LOGITS.
- **005 precedents.** `pm.a3_layer_profile` (:1416) is the residual profile at `p_c` with an L0 identity check at 1e-4.
  `pm.a4_attention` (:1432) is attention to the cue per head. Both are agnostic but use 005's manifest frames.

## 4. Contrasts, nouns and KL

- **`rd.NounSet.build(weights: pm.Weights, exposed, fresh) -> NounSet`** (rd:226) builds:
  - `dw` `[n, d]` float64, `= W_U[:, sg] − W_U[:, pl]`;
  - `db`;
  - `exposed_scorable` (79 indices).

  `NounSet.contrasts(logits) -> [n] float64` (:252) takes `log_softmax` in **float64**; a non-scorable noun is 0.
  `read(delta_ln)` (:266) returns `dw @ ΔLN`. `contrast_from_residual(program, h)` (:270) accepts any `program` object
  with an `.ln_final` method. 101 called `progs.nouns.contrasts(logits)[progs.scorable]`.
- **`pm.contrasts(logits, nouns) -> {lexical_key: c}`** (pm:844) takes `log_softmax` in **float32**. 101 used it only for
  G6's `c_ref`. Do not mix the two.
- Both are model-agnostic: the tokenizer is identical, so the noun ids are too. Build the `NounSet` from each model's own
  `pm.Weights`.
- **KL and the non-noun probability.** `PromptRun.logits` is the full distribution at `p_t`. Compute
  `log_softmax(double)` per run. 101 kept only a logits digest (`ri.logits_digest`, :1166), so 102 must compute KL at run
  time or save logits (about 50k floats per run).

## 5. Gradients (for GRAD and attribution patching)

- **No gradient code exists** anywhere in src, tests or experiments: no `backward`, `requires_grad` or `autograd`.
  - `capture.run_capture` (capture.py:192) and `interventions.run_interventions` (interventions.py:341) both run under
    `torch.inference_mode()`, so neither can produce a gradient.
  - The bridge does not block grad: `run_with_hooks` (`.venv/lib/python3.12/site-packages/transformer_lens/model_bridge/
    bridge.py:3148`) and `forward` contain no `no_grad`. The per-head path `_compute_per_head_result`
    (`generalized_components/attention.py:755–797`) sums the `hook_result` outputs, so head replacements propagate.
- **A new helper is needed.**
  1. Outside inference mode, in eval, and preferably inside `capture.scoped_hook_settings(model,
     InstrumentationSettings(use_attn_result=True))` (capture.py:99), so the numerics match the plain runs.
  2. Call `model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{L}.hook_in", hook)], prepend_bos=False)`. The hook clones
     the activation and writes a leaf `x = act[0, p_c].detach().clone().requires_grad_(True)`.
  3. Compute `c̄ = mean over scorable nouns of (lp[sg] − lp[pl])` from `logits[0, p_t].double().log_softmax(-1)`, then
     `torch.autograd.grad(c̄, x)`. This leaves the HF parameters' `.grad` untouched.
  4. Hooking `blocks.L.attn.hook_result` instead (with `use_attn_result=True`) gives attribution patching per head.
- **Pitfalls:**
  - Tensors captured under inference mode are inference tensors; `clone()` them outside inference mode first.
  - Check `c̄` from the gradient pass against the plain run's contrasts and record the gap.
  - The guarded launchers seal every `forward`, so the gradient helper must be a sanctioned, identity-wrapped entry.
  - `TinyPlural` (§11) is differentiable, so the helper can be tested on the fakes.

## 6. Head weights, LayerNorm, final LayerNorm and unembedding

| API | signature and return | agnostic | pitfall |
|---|---|---|---|
| `ht.HeadWeights.from_model(model, layer=3, head=4)` (ht:113) | float64 `ln_w` (γ of `ln1`, the attention LN = `γ_L`), `ln_b`, `eps`, `W_V [d, d_head]`, `b_V` (zeros if absent), `W_O [d_head, d]`; methods `normalize`, `value`, `scale(x)` (σ), `read_direction(d̂) = W_V(W_O d̂)` (:134) | yes | **the defaults silently select 70M's head**; always pass layer and head |
| `ra.read_weight(head, axis)` (read_assembly:216) | `γ ⊙ W_V W_O axis.direction` (uncentred) | yes | MD-1 needs `w_c^h = C(...)`: `w − w.mean()`, as `ri.read_geometry` does |
| `ht.reconstruct_head_result(weights, row, residuals)` (:139) | `Σ_k A_k v_k W_O` | yes | |
| `ht.ov_levels(...)` (:147) | P1 (`A/σ · (γ⊙CΔr) W_V W_O`), P2, P3, remainder | yes | P1 projected on d̂ is MD-1's (e″) `ŷ` |
| `atp.LayerProgram.from_model(model, layer)` (atp:171) | every head's float64 Q/K/V/O for one layer, rotary from `cfg.rotary_dim` or the HF `rope_parameters` | yes | |
| `atp.ReferenceRow(program, residuals[0..q])` (:237) | `A_ref [heads, keys]` at query `q = len − 1`, keys, values | yes | |
| `hp._row_and_values(program, rr, query_normed, key_normed)` (hp:220) and `hp._attention_output` (:232) | | yes | private; the body of `rd.head_output_change` (rd:1269), **which is fixed to layer 3** (`HEAD_LAYER`) |
| `pm.Weights.from_model(model)` (pm:958) | `W_E, W_U [d, vocab], b_U, ln_final_w/b, eps, attn_b_O per layer`, block-0 MLP, `act_fn` | yes | copies W_E and W_U (about 155 MB each at 768) |
| `pm.Weights.u(noun)` (:976) | `W_U[:, pl] − W_U[:, sg]` | yes | the **opposite sign** to `NounSet.dw` |
| `pm.exact_layer_norm(r, w, b, eps)` (:981) | population variance | yes | |
| `pm.direct_effects(weights, run, nouns, *, p_t, n_layers, universe, final_residual=None)` (:1206) | exact per-noun DLA of every head, MLP and bias, using the run's own scale | yes | the design's DLA uses the one run's scale; compute `⟨γ_f ⊙ C(ΔT_h), ū⟩/σ_one` (ū = mean of scorable `dw`) |
| `lc.LayerWeights.from_model(model, layers=...)` (lc:136) | ln2 and MLP for the layers given | yes | pass explicit layers |

`rd.ReadoutProgram.from_model` (rd:395) is hard-wired to layers 3–5, and `rd.logit_identity` (:677) needs it. For 160M,
use `pm.exact_layer_norm` with the `Weights` final LayerNorm.

## 7. 101's geometry and statistics (ri)

**Reusable by import** (verified signatures):
- **Statistics:**
  - `binomial_tail(n, k) -> Fraction` (:273);
  - `holm_decisions(p_values, alpha=1/40) -> {name: bool}` (:1515), general in m. Thresholds by rank, verified: m=2 →
    26, 25; m=3 → 26, 26, 25; m=4 → 26, 26, 26, 25;
  - `nearest_rank(n, pct)` (:288; 33 of 36);
  - `median(values)` (:491): the mean of the two middle values; ±∞ rules;
  - `ratio(num, den)` (:985): IEEE semantics;
  - `bootstrap_index(n, draws=10000, seed=20261001)` (:1634): **pass 102's seed 20261015**;
  - `interval_ranks` (:1640), `row_medians` (:1645), `median_with_interval(values, index)` (:1656);
  - `binomial_power(n, share, threshold)` (:1762);
  - `encode_nonfinite(value)` (:467), `state_drift` (:2159).
- **Geometry, k = 1:**
  - `ReadGeometry(w_c, w_hat, norm, norm2, d_T)` (:519) can be constructed directly; `d_model` comes from `w_c`.
  - `pair_quantities(dx, geometry) -> Pair` (:623) returns `dr`, `read = (Δr/‖w‖²) w_c`, `off_c = C(Δx − read)`,
    `u_off`, `s = |Δr|/‖w‖` and `overshoot`. It raises if `off_c` vanishes.
  - `edit_vector(arm, pair, v=None)` (:637): `coef·read`, `coef·s·û_off`, or `coef·s·v` for the iso kind, which works
    for any unit `v`.
  - `residual_replacement(arm, x_ref, x_cue, pair, v=None)` (:650): NOOP and swap reuse the captured float32 vector
    exactly.
  - `g2_values` (:661) covers read (parallel, target `r + coef·Δr`), off and iso (orthogonal, r unchanged) and swap.
  - `u_off32_values` (:687).
  - `layer_norm_records(head, gamma_ln2, x′, e)` (:692): `σ(x′)` and `‖γ⊙e‖/σ`, which is the footprint of design §5.

**101-specific** (re-implement with parameters):
- `read_geometry(lock_011)` (:531) reads 011's 512-d lock; use it only for 70M's C004 variable.
- `iso_direction` (:551) uses the fixed `ISO_TAG = "101|iso|{frame_id}|{j}"` (:234) and projects off only `(𝟙, ŵ)`.
  102 needs `102|iso|{model}|{frame_id}|{j}` and orthogonality to all of `V`. Rebuild it from
  `cr.unit(cr.project_off(cr.sha_gaussians(tag, d), basis))` (cr:384, :472, :460).
- `g2_values` cannot score DX, MD, GRAD, NAT or W^h edits, which are neither parallel nor orthogonal; G2's realized `ρ`
  and lengths need new code.
- `run_arm` (:1124) refuses any arm name outside 101's (`arm_role`, :1102), and a ref arm must use a prompt labelled
  `ref`. 102 needs its own `run_arm`, the sole sanctioned entry.
- `capture_sites` (:1113), `RESID_L3`, `HEAD_SITE_KEY` and `PATTERN_L3` (:1086–1088) are fixed to L3 and H04.
- `capture_reference` (:1138) goes through `rd.capture_frame_020`, which raises on 12 heads (`ap.N_HEADS` check,
  rd:354).
- `head_delta` (:1153) goes through `rd.head_output_change`, which is fixed to layer 3.
- Also 101-specific: `measure_frame`, `stage_runs`, `frame_gates`, `run_gates`, `frame_values`, `main_fractions`,
  `primary_statistics`, `secondary_statistics`, `calibration_results`, `prediction_table` (101's arms, tags and families)
  and `WORST` (:265).
- `holm_thresholds(n)` (:278) returns only two thresholds.
- `Configuration` / `PRODUCTION` (:298/:380) enforce 101's numbers and frames when `name == "production"`, and require
  `reference[0] == "ref"`.
- `TOLERANCES` (:388) holds 70M values (G3 1e-4; G5 1e-4 and 1e-3).
- `new_results_state` (:2038), `scientific_dependencies` (:1892) and `freeze_payload` (default model) write the 70M
  model dict.
- `FROZEN_BLOBS` / `assert_frozen_blobs()` (:90/:123) pin 20 modules but **not `read_intervention.py` itself,
  `candidate_screening.py`, `behavior.py` or `provenance.py`**. Their current blobs are `d7db6197…`, `c691868f…`,
  `45218ffb…` and `28c4e592…`; 102's own pin list should add them.

## 8. Ledger, state and digest utilities; phase rules; incidents

- **Keys:**
  - `cr.tagged_key(prompt, cond)` (cr:757) returns `prompt.key|cond`.
  - `cr.untagged(key)` (:761) returns **the first three `|` fields**. For a model-scoped key
    `model|frame|word|id|arm` it would return `model|frame|word`, which is wrong.
  - `cr.assert_ledger_isolated(ledger, forbidden, what)` (:766) checks every key and its untagged form;
    `rr.assert_ledger_isolated` (rr:1782) is the plain intersection.
  - 102 needs its own `untagged` that strips the model prefix and the arm, or separate per-model ledgers in 101's
    format.
- **State and atomic writes:**
  - `rr.write_state_atomic(path, state) -> sha256` (rr:1729): `behavior.validate_json_safe`, canonical JSON with
    `state_sha256`, `os.replace` and fsync.
  - `rd.load_results_state(path)` (rd:1162) verifies the digest.
  - `rr.save_durably(value, path)` (:1717): `torch.save` plus fsync of the file and its directory.
- **Digests:**
  - `rc.content_digest(payload)` (rc:138) is the sha256 of canonical JSON without `content_sha256`.
  - `rc.file_sha256` (:142).
  - `rc.tensor_digest(t)` (:146) hashes shape plus f8 or i8 bytes.
  - `rc.json_safe` (:154) turns non-finite values into None.
  - `rc.program_blob_sha1(path)` (:169) is the git blob id.
  - `pm.canonical_json` (pm:81) uses sorted keys and `allow_nan=False`, so **NaN raises**; encode first. `pm.sha256_text`
    is at (:85).
  - `rr.parameters_digest(model)` (rr:385) and `rr.embedding_digest(W_E)` (:349) are agnostic.
  - `b0c.stage_one_digest` (b0c:1255).
  - `ul.write_table`, `read_table` and `verify_table_index` (ul:461/:470/:1717) handle float64 binary tables.
- **Phase rules.** `ri.assert_phase_allowed(phase, state)` (:2052) and `rr.assert_phase_allowed` (rr:1752) are the
  patterns:
  - calibrate creates the state and reruns only after a recorded incident at a new commit with no scientific path
    changed (run.py:470–479);
  - lock, stage1 and confirm each run once;
  - report may re-render.

  102's phase set differs (contract, freeze, retrodict, with its one v2 repeat, discover, calibrate, lock, stage1,
  stage2, report), so its rules must be new. `ri.scientific_changes` (:1978) holds 101's path list.
- **Incidents in the 101 runner:**
  - `_record_incident` (run.py:383) writes `confirmation.incident` after the ledger, writes the state, then a `_recheck`
    (:365).
  - `_record_phase_incident` (:394) appends to `phases[phase].incidents` with `after_ledger`; the phase is then refused
    for good.
  - `_record_calibration_incident` (:404).
  - `_preserve_partial` (:411) saves the tensors measured so far durably, with their digests.
  - The ledger is written to disk **before** the first prompt of every phase (:500, :690, :814).
  - `pytest_free_guard` (:103) refuses forward entry points during weight-only steps.

## 9. Earlier executed-key ledgers (for G7)

- **Full keys exist only in the git-ignored local `outputs/experiment-NNN/results.json`** (`executed_prompt_keys`, plus
  `calibration_executed` for 101), for 005–025 and 101:

  | experiments | keys |
  |---|---|
  | 005–012 | 36–930 |
  | 013–019 | 1,134–2,916 |
  | 020 | 30,132 |
  | 021 | 33,192 |
  | 022 | 21,960 |
  | 023 | 3,060 |
  | 024 | 4,320 |
  | 025 | 90,720 (tagged) |
  | 101 | 2,016 S1/S2 + 2,016 calibration (tagged) |

  The format is `frame_id|word|token_id[|tag]`. **They are not token sequences.**
- **Committed digests:**
  - 101's `evidence/confirmation-record-2026-10-14.json` holds `{count, sha256}` for both ledgers. The sha256 is that of
    `canonical_json(sorted(keys))`, verified against the local file.
  - 021–025's committed confirmation records have `ledger.executed_prompt_keys(_sha256)`.
  - 020's results state is pinned by `closure.json`, through `rc.verify_020_closure`.
  - **No committed digest of 005–019's executed prompt keys was found**, so their local files cannot be authenticated.
    013's lock pins `ledger_012_sha256`, but that is 012's *pair* ledger, a different object.
- **Frame sources** for mapping `frame_id` to token ids:
  - `ul.load_frozen_inputs(...)`: `.pool.frames`, `.confirmations["006"…"020"]` and `.confirmation_020.frames`;
  - 022's and 023's `confirmation-v1.json` `frames` (with `prefix_ids` and `suffix_ids`; 024 and 025 added no frames);
  - 101's `confirmation-v1.json` `frames` (1–36).

  101 executed only frames 1–36, so C's 37–60 appear in no ledger.

## 10. The freeze machinery

- **`ri.exclusions_from_committed(*, confirmation_023, confirmation_024, confirmation_025, prior) -> Exclusions`**
  (:746) is reusable. 101's runner builds it from `b0c.CONFIRMATION_RELATIVE_PATH`, `cr.load_024(root)["confirmation"]`,
  `ri.load_025(root)` and `cr.prior_nouns(root)` (run.py:205–227), with no tokenizer and no model.
- **`ri.candidate_status(tokenizer, number, text, exclusions, config, candidate_ids_025, taken) -> (entry, Frame|None)`**
  (:778) applies 101 §11's rules: text exclusion, structure for ref and primary, stratum prefix and suffix equality,
  `P_C_RANGE` (4, 7), earlier cues, 025's words, target forms, number words and adjective reuse.
  - **It names frames `coordinated-adjective-101-{nn}` internally** (`frame_id_for`, :774). That fits 37–60, but 61–96
    must be renamed (rebuild the `Frame`).
- **`ri.freeze_payload`** (:875) is not reusable. It hard-codes 101's candidates, `expected_picks`, manifests and
  digests.
- **102's freeze must add:**
  - for **61–96 only**, the 101-adjective rule (the 60 adjectives and ids are in 101's `confirmation-v1.json`
    `candidates[*].adjective` and `adjective_id`) and the 101-text rule. Applied to 37–60 these rules would exclude
    every one of them;
  - a skip of the flagged candidates (design §15's list) before taking the first 12 eligible;
  - the human-check replacement list;
  - a tokenizer rebuild of frames 37–60 (101's file lists their eligibility, not their `prefix_ids`).
- **Observation:** candidates 63 `dusty` and 66 `hot` share an adjective with D's `012-2` and `017-1`. The rules allow
  this (`frame_tokens` is "not applied"); it is a design choice to be aware of.

## 11. Test infrastructure

- **`tests/plural_fakes.TinyPlural(*, seed=0, d_model=8, n_heads=2, d_mlp=16, n_layers=2, d_vocab=16)`**
  (plural_fakes.py:66) is a real parallel-residual block: LayerNorm, exact GELU, causal attention, per-head results.
  - **Every size is configurable.** The 020 world uses `TinyPlural(seed=3, d_vocab=60000, n_layers=6, n_heads=8)`
    (test_experiment_020_runner.py:49).
  - For a 160M-shaped fake, use n_layers=12 and n_heads=12 with d_model divisible by 12 (24 or 48) and d_vocab above the
    largest token id.
  - **Hooks:** `embed.hook_out`, `blocks.l.{hook_in, attn.hook_out, attn.hook_result` (fires only with
    `use_attn_result`), `attn.hook_pattern, mlp.out.hook_in, mlp.hook_out, hook_out}`, `ln_final.hook_out`,
    `unembed.hook_out`. That is every hook 102 needs.
  - `rotary_dim=0`, so there is no rotation; `atp` handles that.
  - It has no `b_Q`/`b_K`/`b_V` (the helpers default these to zero), no `original_model`, no `named_parameters`
    (`rr.parameters_digest` walks the attributes) and no `to_tokens`.
  - It is differentiable outside inference mode.
- **`tests/instrumentation_fakes.TinyBridge`** (2 layers, 2 heads, d 3) records `fired_hooks` and `last_grad_enabled`.
- **Tiers** (`tests/conftest.py`):
  - `CURRENT_EXPERIMENT = "101"` (:37). It must become "102", and `tests/test_tiers.py:89–95` then requires
    `tests/test_experiment_102_runner.py` to exist.
  - Classification is by path (:65): runner files `test_experiment_NNN(_runner).py`; the file
    `test_pythia_bridge_contract.py` or an in-file `pythia_smoke` marker for smoke.
  - A = unit and not slow, the bare default; B = not historical; C = B plus the smoke opt-in (:124); D = historical.
- **Commands** (docs/INSTRUMENTATION.md:168–190): `uv run pytest -q`, `--tier B`, `HF_HUB_OFFLINE=1 uv run pytest
  --tier C -q`, `OMP_NUM_THREADS=2 uv run pytest --tier D -q -n 3 --dist loadfile`.
- **Runtimes** (101 gate at `40829d2`): A 578 passed in 67 s; C 645 passed in 12 min 2 s.
- **101's tier B** (`tests/test_experiment_101_runner.py`) chains fake worlds 020 → 022 → 023 → 024 → 025 → 101. That
  chain is needed to fake `rc.verify_020_closure` and the committed inputs, so a 102 runner test that keeps
  `ul.load_frozen_inputs` will inherit it.
- **101's tier-C pattern** (test_read_intervention.py:660–860) guards against any 101 prompt by token sequence and refuses
  every outcome function. 160M has no spent texts, so a 160M tier-C test may touch only the neutral prompts.

## 12. 101's guarded launchers as a template

`experiments/101-read-component-intervention/evidence/confirm-2026-10-14/launch_confirm.py` (631 lines) is the most
complete. Reusable parts:
- The modes rehearsal, smoke and production, each mandatory and named by an environment variable, with production
  tokens naming the lock and table digests.
- An audit hook installed **before** any import: a pure `decide(event, args, production)` (:132) allow-list of writes
  (`WRITABLE`, temporary state files and their renames, the outputs `mkdir`), `READABLE_OUTPUTS` (:81; 020's results
  are needed), and `hook_self_test()` (:183) with allowed and refused event tuples.
- Guards:
  - `torch.nn.Module.__call__` is replaced globally;
  - the low-level entries (`capture.run_capture`, `interventions.run_interventions`, `pm.capture_prompt`,
    `pm.run_patched`, `rd.capture_frame_020`) are wrapped by identity, and `_sweep_aliases` (:357) does the same across
    `sys.modules`;
  - `_sanctioned_run_arm` (:323) checks allowed keys, refuses a repeat and requires the ledger on disk;
  - `_seal_model` (:369) seals the instance and class `forward`, `run_with_hooks`, `run_with_cache` and `generate`;
  - `_counted_load` (:419) permits **one** model load;
  - `production_runs.jsonl` logs each run at admission.
- `preflight()` (:432):
  - bytecode off, `HF_HUB_OFFLINE`, the repository root, a clean tree, and the runner's git state;
  - environment identity with the lock run, including the **70M snapshot file hashes only** (`SNAPSHOT`, :253);
  - the lock and preregistration; module binding and pinned blobs; the state; the runner imported by
    `spec_from_file_location`; the key accounting; the hook self-test.
- The smoke mode compares the guarded run with an unguarded reference bit for bit and tests every refusal. Production
  refuses a tty, creates an O_EXCL sentinel, turns SIGTERM into `KeyboardInterrupt` during the call only, ignores SIGHUP
  and writes an O_EXCL record.
- **Adaptations for 102:**
  - a counted load per spec (calibration, stage 1 and stage 2 load both models);
  - both snapshots' hashes;
  - model-scoped allowed keys;
  - the gradient helper and the head-clamp runner as sanctioned entries;
  - smoke on the smoke-only texts, and on 160M only after the MD-1 commit;
  - the freeze launcher (`freeze-2026-10-14/launch_freeze.py`) as the tokenizer-only template.

## 13. What would trip a 160M run (extends the 160M survey §2)

Confirmed from the survey: `cs` (:60, :77–80, :134), ht's constants (:49), `ra.COMPONENT_ORDER` (:59), `rd.READOUT_LAYERS`
(:61) and its `L0{layer}.H0{index}` labels (rd:289–290, 347–349, 589–591, 1216–1217, 1250–1252, 1498–1500),
`attention_paths.head_key` (:119), ul's `ModelPrograms` (:625–651), and the test contract.

**New items** (details in the sections named):
- `ul.ModelPrograms.from_model` loads 011's, 012's and 017's 512-d locks, so it fails on 768 (§2, §7).
- `rd.capture_frame_020` checks `ap.N_HEADS == 8` (rd:354) (§7).
- `ht.HeadWeights.from_model` defaults to (3, 4) (§6).
- `rd.head_output_change` and `ri.head_delta` are fixed to layer 3; `ri.run_arm` and `ri.capture_sites` to L3/H04
  (§7).
- The ISO tag, `ri.holm_thresholds` and the bootstrap seed (§7).
- `cr.untagged`; the model-free `Prompt.key` and `PromptCache`; the `sg`/`pl` labels (§2, §8).
- The 70M model dict written by `ri.new_results_state` and `ri.scientific_dependencies`. Frozen-file validators check the
  stored dict (pm:428, rd:1035, ht:302, cs:180); that is harmless for reading.
- No `RESID_PRE.L{n_layers}` (§3); `inference_mode` (§5); tier C and the launcher's single load (§1, §12); NaN in
  `canonical_json` (§8); float32 against float64 contrasts (§4).

## Recommended module split for 102

- **`src/neural_decompiler/read_discovery.py` (MD-1, agnostic).**
  - Thresholds and the D1/D2 rule.
  - One-and-two bidirectional patching with explicit `ref`/pool labels, built on `pm.run_patched`.
  - `rec_f`; the profiles R_c and R_t; the layer rule.
  - Attention candidates; singleton and joint head patches; prefixes; robustness-map prefixes.
  - `d̂_T^h`, `w_c^h` and Gram–Schmidt `V`; the held-out axis; P1 R²; the position geometry.
  - Naive selections (ATTN, DLA, TOP) and the attribution ranking.
  - A float64 record with digests, and the stop labels.
- **`src/neural_decompiler/read_probe.py`** (or a section of the next module): the gradient helper, a head clamp or
  recompute for any layer (`atp.LayerProgram` + `hp._row_and_values`), KL and the non-noun probability. These are the
  sanctioned forward entries.
- **`src/neural_decompiler/read_transfer.py`.**
  - k-general geometry (`P_V`, `P_W`, `R_⊥`, `R̃_⊥`, `û_off`, ρ, λ), reusing `ri.pair_quantities` and
    `ri.edit_vector` for k = 1.
  - Baselines (DX, MD, PC1, LDA, GRAD, NAT/DORM, W^h, naive reads) and ISO with the 102 tag.
  - Arm specs by class and model-scoped schedules and keys; 102's own `run_arm`.
  - Measurements; G0–G7 with per-model tolerances.
  - Calibration (ε, τ(ρ), pooled ladders, OFF medians) and the PT table.
  - Statistics (R, I, M, position, A_neg, B, H, PS, PT, PER_ITEM, PC), serial and Holm stages through
    `ri.holm_decisions`; labels and verdicts; the bootstrap with seed 20261015.
- **`src/neural_decompiler/frames_102.py`** (or part of `read_transfer`): the freeze (37–60 rebuilt, 61–96 with the new
  rules, the flagged skip, human-check replacements) and G7 isolation by token sequence over every frame source.
- **`experiments/102-…/run.py`:** the phases; per-model state and ledgers; incidents and partials in 101's pattern; 102's
  own `FROZEN_BLOBS` (101's 20 plus ri, candidate_screening, behavior, provenance).
- **Tests:**
  - `tests/test_read_discovery.py` and `tests/test_read_transfer.py` (tier A, on `TinyPlural` 6×8 and 12×12);
  - `tests/test_experiment_102_runner.py` (tier B);
  - a separately gated 160M contract test;
  - conftest `CURRENT_EXPERIMENT = "102"`.

## Top 10 pitfalls

1. **The contract test and tier C.** A 160M test behind `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE` would run at every tier-C
   gate before authorization 0. Give it its own variable, and replace the index-based request slicing (written for 8
   heads).
2. **Never route 160M through 70M-bound objects:** `ul.ModelPrograms`, `rd.capture_frame_020`, `ri.capture_reference`,
   `ri.head_delta`, `ri.capture_sites`, `rd.ReadoutProgram`.
3. **Always pass `(layer, head)` to `ht.HeadWeights.from_model`.** The defaults silently give `L03.H04`.
4. **Gradients need new code outside `inference_mode`.** Clone captured inference tensors, use `torch.autograd.grad`,
   keep `use_attn_result=True` for matching numerics, and sanction the helper in the launcher.
5. **Keys.** `pm.Prompt.key` has no model, and `cr.untagged` returns the first three fields, so a model prefix breaks
   isolation. `pm.frame_prompts` labels `sg`/`pl` while 101's D keys use `ref` and `cardinal:pl`.
6. **ISO and Holm.** `ri.iso_direction` carries the 101 tag and projects off only `(𝟙, ŵ)`. `ri.holm_thresholds` covers two
   families; use `ri.holm_decisions` for three or four. `ri.bootstrap_index` must be given seed 20261015.
7. **No `RESID_PRE.L{n_layers}`.** At L* = 11, G3, SITE and WPT need `RESID_POST.L11`, and `capture_sites` must change
   with them.
8. **Ledgers.** The full earlier ledgers are local and git-ignored, and no committed digest of 005–019's executed keys
   was found. Every ledger stores `frame|word|id`, not token sequences, so G7 needs the frame sources mapped to
   `prefix_ids` and `suffix_ids`. `ul.load_frozen_inputs` needs the local `outputs/experiment-020/results.json`.
9. **The freeze.** `ri.candidate_status` names frames `…-101-NN`. Apply the 101-adjective and 101-text rules to 61–96
   only, skip the flagged candidates, and rebuild 37–60 from the tokenizer.
10. **Numerics and serialization.** `pm.canonical_json` rejects NaN. `pm.contrasts` (float32) and `NounSet.contrasts`
    (float64) differ. Replacements must be float32 of the captured shape (`[1,1,d]`, or `[1,1,1,d]` for a head). The
    101 tolerances are 70M's; 160M's come from the contract phase.
