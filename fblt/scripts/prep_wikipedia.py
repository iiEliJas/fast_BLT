"""
Downloads a Wikipedia language edition from HuggingFace, shuffles it
deterministically (seed=42), splits it into train/heldout, and writes raw UTF-8
byte streams separated by '\n' plus a manifest with per-article offsets.

Usage:
    python fblt/scripts/prep_wikipedia.py [--config 20231101.simple] \
        [--out-dir data/simplewiki] [--seed 42]

Requires the `datasets` package (`pip install -e .[data]`).
"""

import argparse
import hashlib
import json
import os
import random
import sys

SEED = 42
SOURCE = "wikimedia/wikipedia"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default="20231101.simple", help="Wikipedia edition, e.g. 20231101.simple"
    )
    ap.add_argument("--out-dir", default="data/simplewiki")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--heldout-frac", type=float, default=0.05)
    ap.add_argument(
        "--target-bytes",
        type=int,
        default=0,
        help="Stop after this many raw bytes (0 = the whole edition)",
    )
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "Error: 'datasets' library not installed. Run: pip install -e .[data]", file=sys.stderr
        )
        return 1

    print(f"Streaming {SOURCE} ({args.config}) from HuggingFace...")
    ds = load_dataset(SOURCE, args.config, split="train", streaming=True)

    articles = []
    total = 0
    next_report = 50 << 20
    for row in ds:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        data = text.encode("utf-8", errors="replace")
        articles.append({"data": data, "index": row.get("id", len(articles))})
        total += len(data) + 1
        if total >= next_report:
            print(f"  read {total / 1e6:.0f} MB, {len(articles)} articles", flush=True)
            next_report += 50 << 20
        if args.target_bytes and total >= args.target_bytes:
            break

    print(f"Read {len(articles)} non-empty articles, {total / 1e6:.1f} MB")

    rng = random.Random(args.seed)
    rng.shuffle(articles)

    n_train = int(len(articles) * (1.0 - args.heldout_frac))
    split = {"train": articles[:n_train], "heldout": articles[n_train:]}

    streams = {}
    index = {}
    for split_name, items in split.items():
        buf = bytearray()
        entries = []
        for item in items:
            offset = len(buf)
            buf += item["data"]
            buf += b"\n"
            entries.append(
                {"offset": offset, "length": len(item["data"]), "path": str(item["index"])}
            )
        streams[split_name] = bytes(buf)
        index[split_name] = entries

    os.makedirs(args.out_dir, exist_ok=True)

    out_paths = {}
    for name in ("train", "heldout"):
        p = os.path.join(args.out_dir, f"{name}.bin")
        with open(p, "wb") as fh:
            fh.write(streams[name])
        out_paths[name] = p

    manifest = {
        "seed": args.seed,
        "source": SOURCE,
        "config": args.config,
        "total_articles": len(articles),
        "kept_articles": len(articles),
        "split_counts": {
            "train_articles": len(split["train"]),
            "heldout_articles": len(split["heldout"]),
        },
        "bytes": {
            name: {
                "path": out_paths[name],
                "sha256": hashlib.sha256(streams[name]).hexdigest(),
                "size_bytes": os.path.getsize(out_paths[name]),
            }
            for name in ("train", "heldout")
        },
        "index": index,
    }

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    tr = manifest["bytes"]["train"]["size_bytes"]
    ho = manifest["bytes"]["heldout"]["size_bytes"]
    print(f"train.bin   {tr / 1e6:.2f} MB ({len(split['train'])} articles)")
    print(f"heldout.bin {ho / 1e6:.2f} MB ({len(split['heldout'])} articles)")
    print(f"Total: {(tr + ho) / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
