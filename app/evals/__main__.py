"""python -m app.evals [--split dev|heldout|all] [--config rules,no_analytics,...] [--json PATH] [--misses]"""
import argparse
import json
import sys

from app.evals.golden import heldout_intact
from app.evals.harness import CONFIGS, markdown, run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.evals")
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"])
    ap.add_argument("--config", default=",".join(CONFIGS))
    ap.add_argument("--json")
    ap.add_argument("--misses", action="store_true")
    a = ap.parse_args(argv)
    if a.split != "dev" and not heldout_intact():
        print("ERROR: data/golden/heldout.json differs from HELDOUT.sha256. Held-out calls must not be edited; "
              "refusing to report held-out numbers.", file=sys.stderr)
        return 2
    results = [run(c, a.split) for c in a.config.split(",")]
    print(markdown(results))
    if a.misses:
        for r in results:
            print(f"\n## misses [{r.config}/{r.split}]"); print("\n".join(r.overall.misses) or "none")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump([r.asdict() for r in results], f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
