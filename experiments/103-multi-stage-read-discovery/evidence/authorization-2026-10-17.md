# Experiment 103: the user's authorization (2026-10-17)

Recorded by the assistant (Claude) from the user's answers in the Claude Code session, after Experiment 102 closed
(`fcb11c5`) and its post-closure diagnostic (`fc7acf9`). The session goal, verbatim: "do your thing and keep research
ongoing until we get a breakthrough and answer to our question".

The assistant asked two questions (AskUserQuestion). The user's answers, verbatim:

1. **"Experiment 103 would test a multi-stage discovery procedure (MD-2) blind on a third model, the real generalization
   test. May I download Pythia-410M-deduped for it? Source: Hugging Face, EleutherAI/pythia-410m-deduped, about 0.9 GB of
   weights, pinned to one revision; stored in the local Hugging Face cache."** The user chose **"Yes, download 410M
   (Recommended)"**, described as: "One pinned download, used only by 103's blind-transfer phase after MD-2 is frozen
   and its discovery data is guarded."
2. **"Once 103 is designed, AI-reviewed and implemented, how should its phases run?"** The user chose **"Same as 102:
   autonomous (Recommended)"**, described as: "Each phase when its gate passes; I stop and report on any stop, incident or
   failure; I commit your reserved records after independent AI integrity reviews. You still do the human linguistic
   check of the new frames."

## The download (done 2026-10-17)

`EleutherAI/pythia-410m-deduped` at revision `c4fc8d586d62df497f1f9b69d66d3ca419992d3e` (the Hub's `main` at download
time). Only five files were downloaded, into the local Hugging Face cache:

| file | bytes | sha256 |
|---|---|---|
| config.json | 570 | `d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6` |
| model.safetensors | 911,373,632 | `e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae` (equals the Hub's LFS sha256) |
| special_tokens_map.json | 99 | `6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad` |
| tokenizer.json | 2,113,710 | `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624` |
| tokenizer_config.json | 396 | `70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f` |

The three tokenizer files are byte-identical to 70M's and 160M's pinned ones, so every frame's token sequence, and every
freshness guard by token sequence, is the same for the three models. Architecture: 24 layers × 16 heads, `d_model`
1024, parallel attention and MLP, rotary positions (25 %).

**Blindness.** No 410M forward pass on any task prompt runs before 103's frozen blind-discovery phase. Until then the
model is loaded only by that phase's contract-style checks on neutral prompts, if the design calls for them.
