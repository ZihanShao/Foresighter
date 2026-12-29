"""Aggregate user-scored records. Input is read from the specified local file only."""
import argparse
from collections import defaultdict
import json
import math
from statistics import mean


def score(suite, records, expected_tasks=22):
    if suite not in ("qwen", "dense", "moe") or expected_tasks < 1:
        raise ValueError("Invalid suite or task count")
    groups = defaultdict(list)
    for row in records:
        key = row["task"]
        if not isinstance(key, str) or not key:
            raise ValueError("Every record needs a task key")
        if suite == "moe":
            loss, count = float(row["loss_sum"]), row["num_tokens"]
            if type(count) is not int or count <= 0 or not math.isfinite(loss) or loss < 0:
                raise ValueError("Invalid loss or token count")
            groups[key].append((loss, count))
        else:
            value = float(row["score"])
            if not 0 <= value <= 1:
                raise ValueError("Scores must be fractions")
            groups[key].append((value, 1))
    if len(groups) != expected_tasks:
        raise ValueError(f"Expected {expected_tasks} tasks, got {len(groups)}")
    values = {task: math.fsum(x for x, _ in group) / sum(n for _, n in group)
              for task, group in sorted(groups.items())}
    macro = mean(values.values())
    if suite == "moe":
        return {"tasks": values, "macro_ppl": math.exp(macro)}
    return {"tasks": values, "percent": 100 * macro}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["qwen", "dense", "moe"])
    parser.add_argument("input")
    parser.add_argument("--tasks", type=int, default=22)
    args = parser.parse_args()
    with open(args.input, encoding="utf8") as f:
        print(json.dumps(score(args.suite, (json.loads(line) for line in f), args.tasks), indent=2))
