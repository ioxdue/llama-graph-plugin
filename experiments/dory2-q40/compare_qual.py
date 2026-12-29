import argparse
import json
from pathlib import Path

DEFAULT_EXP_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Side-by-side comparison of two run_quality.py JSON outputs.")
    ap.add_argument("--base", default=str(DEFAULT_EXP_DIR / "qual_baseline_q4km_nt.json"))
    ap.add_argument("--cand", default=str(DEFAULT_EXP_DIR / "qual_cand_q40_nt.json"))
    ap.add_argument("--chars", type=int, default=700, help="Max characters printed per response.")
    args = ap.parse_args()

    with open(args.base, encoding="utf-8") as f:
        b = json.load(f)["results"]
    with open(args.cand, encoding="utf-8") as f:
        c = json.load(f)["results"]

    for pid, bv in b.items():
        if pid not in c:
            print(f"\n================ {pid} (missing in cand) ================")
            continue
        cv = c[pid]
        exact = bv["content"] == cv["content"]
        print(f"\n================ {pid} (exact_match={exact}) ================")
        print(f"BASE  finish={bv['finish_reason']} gen={bv['predicted_n']} tg={bv['tg_tps']} pass={bv['grade']['passed']}")
        print(bv["content"][:args.chars])
        print(f"--- CAND  finish={cv['finish_reason']} gen={cv['predicted_n']} tg={cv['tg_tps']} pass={cv['grade']['passed']}")
        print(cv["content"][:args.chars])


if __name__ == "__main__":
    main()
