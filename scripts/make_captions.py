"""为 latent 数据集生成 caption 列表（顺序与 manifest.paths 一致）。

首轮云端用"风格级"固定 caption（同画风域足够）；后续可换成逐图自动打标。
"""

from __future__ import annotations

import argparse
import json
import os

DEFAULT_TEMPLATE = ("a traditional Chinese guofeng anime illustration, elegant character, "
                    "intricate hanfu, soft cinematic lighting, highly detailed, masterpiece")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    args = ap.parse_args()
    man = json.load(open(args.manifest, encoding="utf-8"))
    caps = [args.template] * len(man["paths"])
    json.dump(caps, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {len(caps)} captions -> {args.out}")


if __name__ == "__main__":
    main()
