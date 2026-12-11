# Does the mask select the target or its predecessor?

For causal SFT, logit `i` predicts token `i+1`. Let `A` be the set of response
token positions inside a sample after truncation. The supervised positions
must be exactly `{j−1 | j ∈ A, j > 0}` and the selected labels must be the
token IDs at `j`. No pad or cross-sample target is eligible. Putting one
sample in a pack must not change its supervised targets.

[`check.py`](check.py) runs Primus's real Alpaca formatter and both tokenization
paths. Its independent oracle uses the full tokenizer's character offsets
against the literal answer `~~`, not Primus's masks or segment-prefix
lengths. It checks an answer truncated away, an exact-fit answer, and padding
after an answer. One-sample packs isolate target alignment from attention,
position IDs and cross-example packing. No weights or GPU are needed.

**Implementation counterexample:** with the DeepSeek V2 Lite tokenizer, the
answer is one token (`4699`). In the padded sample, logit 31 should predict
that token. The non-packed path instead selects logit 32 and target `100001`
(padding). In an exact-fit sample it selects no target at all. The packed
path selects 31/4699 in both cases; both paths pass the truncation control.
This is not a floating-point difference or the separate global-denominator
issue. [`observations.jsonl`](observations.jsonl) also contains the comparison
with the Qwen3-30B-A3B tokenizer.

The [DeepSeek V2 Lite non-packed recipe](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/deepseek_v2_lite-BF16-sft.yaml)
uses Alpaca. [`SFTDataset.__getitem__`](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/megatron/sft/dataset.py#L76-L90)
calls the bound helper, which [shifts labels but not the mask](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/megatron/sft/preprocessing.py#L214-L232).
The [forward step](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/megatron/sft/forward_step.py#L365-L384)
weights per-token losses with that mask. In contrast, the [packed helper shifts both](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/megatron/sft/packing.py#L306-L329).
The [Qwen3-30B-A3B SFT recipe](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/examples/megatron/configs/MI355X/qwen3_30B_A3B-BF16-sft-packed.yaml)
requests **packed** data: the non-packed Qwen result is a contrast, not a
failure of that preset. These are dataset-boundary observations on a synthetic
Alpaca row, not measurements of training accuracy.

## A cache hit must reproduce today's packs

[`pack_cache.py`](pack_cache.py) compares **every returned tensor in order** against a cache-disabled build, not against the cache key. Eight synthetic local Alpaca rows and a byte tokenizer form three multi-sample packs at length 512. With `sft_bridge_compat_inline_bos=True`, cold and warm seed 1234 match. Requesting seed 5678 in the same cache directory still returns 1234's packs. A fresh 5678 build differs. The [builder consumes the shuffle seed but the key does not](https://github.com/AMD-AGI/Primus/blob/462ae1552236ae7329d449e70c418ed8659e4a56/primus/backends/megatron/sft/packing.py#L443-L525); the MI355X DeepSeek-V2-Lite and Llama-2-70B bridge-aligned SFT recipes enable that mode. This does not establish sample loss, a change in final accuracy, or a seed dependency for default first-fit-decreasing packing.

Run `PYTHONPATH=/path/to/Primus python3 target_mask/pack_cache.py` with CPU PyTorch, `datasets`, NumPy and `filelock`. Exit 1 is expected on the pinned source. Passing control on a scratch copy: pass `seed=seed` to `_build_pack_cache_key` and include `shuffle_seed={seed if bridge_compat_inline_bos else None}` in its digest input. [Stock and control observations](pack-cache.jsonl). No pretrained weights, network or shared cache required.

## Reproduce
Use a clean checkout at the Primus SHA in the report, CPU PyTorch, NumPy and
Hugging Face `tokenizers`. No model weights or gated downloads:

```bash
curl -fL 'https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/resolve/604d5664dddd88a0433dbae533b7fe9472482de0/tokenizer.json' -o /tmp/deepseek-tokenizer.json
python3 target_mask/check.py --primus /path/to/Primus --tokenizer /tmp/deepseek-tokenizer.json --pad-id 100001
curl -fL 'https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/tokenizer.json' -o /tmp/qwen-tokenizer.json
python3 target_mask/check.py --primus /path/to/Primus --tokenizer /tmp/qwen-tokenizer.json --pad-id 151643
```

To check a modified worktree instead, replace `--primus DIR` with `--candidate DIR`. The oracle and tokenizer remain outside that tree; the report includes the resolved root, HEAD and hashes of the bound helper sources (HEAD alone does not identify uncommitted edits). Use a fresh process and an isolated candidate worktree. `--primus` retains the clean-source requirement.

Each invocation exits 1 **with six checks** on the observed revision. Exit 0
means the specification held for all six checks; an exception is not evidence
of a mask mismatch.

As a repair control, on an isolated copy we shifted only `loss_mask_tensor`
one position to the left before the existing last-slot zeroing. The unchanged
checker passed all 12 comparisons with the two tokenizer files. No upstream
fix is assumed or required to reproduce the original counterexamples.
