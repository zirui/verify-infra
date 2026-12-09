"""Does SFT supervise the next token's role in both packed and non-packed data?"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--primus", type=Path, help="replay a clean Primus checkout")
    source.add_argument("--candidate", type=Path, help="check a modified Primus worktree")
    cli.add_argument("--tokenizer", type=Path, required=True, help="Hugging Face tokenizer.json")
    cli.add_argument("--pad-id", type=int, required=True)
    args = cli.parse_args()
    root = (args.candidate or args.primus).resolve()
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if args.primus and subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--", "primus"]):
        cli.error("need clean Primus sources")
    sys.path.insert(0, str(root))
    from primus.backends.megatron.sft.formatters import create_formatter
    from primus.backends.megatron.sft.packing import _build_packed_sequence, _tokenize_no_pad
    from primus.backends.megatron.sft.preprocessing import normalize_sft_sample, tokenize_formatted_sft_sample

    bindings = {}
    for fn in (create_formatter, _build_packed_sequence, _tokenize_no_pad, normalize_sft_sample, tokenize_formatted_sft_sample):
        path = Path(sys.modules[fn.__module__].__file__).resolve()
        bindings[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()

    sample = normalize_sft_sample({"instruction": "Reply.", "output": "~~"})
    text = create_formatter("alpaca").format_sample(sample)
    hf = Tokenizer.from_file(str(args.tokenizer))
    tokenizer = SimpleNamespace(tokenize=lambda s: hf.encode(s).ids, pad=args.pad_id)
    tokens = hf.encode(text.text)
    start = text.text.index("~~")
    assert not any(left < start < right for left, right in tokens.offsets), "ambiguous boundary token"
    answer = [i for i, (left, right) in enumerate(tokens.offsets) if right > left >= start]
    assert answer and answer[0] > 0
    checks = []
    for case, length in (("answer_truncated", answer[0]), ("exact_fit", len(tokens.ids)),
                         ("padded", len(tokens.ids) + 2)):
        # A logit at position t predicts token t+1. The oracle uses the answer's
        # character offsets, never a mask or prompt-prefix token count from Primus.
        positions = [i - 1 for i in answer if i < length]
        targets = [tokens.ids[i + 1] for i in positions]
        _, labels, mask = tokenize_formatted_sft_sample(text, tokenizer, length)
        raw = _tokenize_no_pad(text, tokenizer, length)
        pack = _build_packed_sequence([0], [raw], length, args.pad_id)
        for path, y, m in (("non_packed", labels, mask), ("packed", pack["labels"], pack["loss_mask"])):
            observed = m.nonzero().flatten().tolist()
            selected = y[m.bool()].tolist()
            checks.append(dict(case=case, path=path, expected_positions=positions, positions=observed,
                               expected_targets=targets, targets=selected,
                               status="pass" if (positions, targets) == (observed, selected) else "mismatch"))
    print(json.dumps(dict(primus=revision, root=str(root), bindings=bindings, tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                          pad_id=args.pad_id, checks=checks)))
    raise SystemExit(int(any(c["status"] != "pass" for c in checks)))
