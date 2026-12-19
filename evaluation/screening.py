"""Frozen predictions only. Recompute decision metrics without retraining or tuning."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import os
root=Path(__file__).resolve().parents[1]
here=root/'output/statistics'
base=root/'results'
def read(name):
    refit=os.environ.get("HUMID_ADSORPTION_REFIT")=="1" and name=="z_predictions.csv"
    path=(root/"output/refit" if refit else base)/name
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


truth = {int(r["row"]): r for r in read("z_truth.csv")}
pred = {(int(r["row"]), int(r["seed"])): r for r in read("z_predictions.csv")}
seeds = [17, 43, 71]
pair = ["Tweedie", "ET20"]
assert len(pred) == 3 * len(truth) == 1083
assert all(r["group"] == truth[i]["group"] for (i, _), r in pred.items())
q = {i: float(r["q"]) for i, r in truth.items()}
assert all(math.isclose(math.log1p(q[i]), float(r["y"]), abs_tol=1e-15)
           for i, r in truth.items())
group = {i: r["group"] for i, r in truth.items()}
active = {i for i in q if q[i] > 1}
group_size = Counter(group.values())
denom = len(group_size)
budget = math.ceil(len(q) * 0.10)
hits = {}
for seed in seeds:
    chosen = {}
    for model in pair + ["twoStage"]:
        order = sorted(q, key=lambda i: (-float(pred[i, seed][model]), i))
        chosen[model] = set(order[:budget])
        hit = chosen[model] & active
        hits[f"{model}_{seed}"] = {
            "hits": len(hit),
            "hit_group_counts": sorted(Counter(group[i] for i in hit).values()),
            "selected_groups": len({group[i] for i in chosen[model]}),
            "precision": len(hit) / budget,
            "recall": len(hit) / len(active),
        }
    hits[f"shared_selections_{seed}"] = len(chosen[pair[0]] & chosen[pair[1]])
    assert chosen[pair[0]] & active == chosen[pair[1]] & active


def err(i, model, scale):
    target = q[i] if scale == "q" else float(truth[i]["y"])
    return mean(abs(target - (math.expm1(value) if scale == "q" else value))
                for value in (float(pred[i, s][model]) for s in seeds))


def metrics(rows, scale="y"):
    size = Counter(group[i] for i in rows)
    losses = [math.fsum(err(i, m, scale) / size[group[i]] for i in rows)
              / len(size) for m in pair]
    return dict(rows=len(rows), groups=len(size), Tweedie=losses[0], ET20=losses[1],
                gain=1 - losses[1] / losses[0])


result = {"macro_log": metrics(q), "macro_mg_g": metrics(q, "q"),
          "active": metrics(active), "budget": budget, "screen": hits}
total = result["macro_log"]["Tweedie"] - result["macro_log"]["ET20"]
parts = [[i for i in q if q[i] == 0], [i for i in q if 0 < q[i] <= 0.01],
         [i for i in q if 0.01 < q[i] <= 1], active]
assert set(parts[0] + parts[1]) == {i for i in q if truth[i]["reliability"] != "Reliable"}
for ref, part in zip(read("decomposition.csv"), parts, strict=True):
    d = math.fsum((err(i, pair[0], "y") - err(i, pair[1], "y")) / group_size[group[i]]
                  for i in part) / denom
    assert abs(d/total - float(ref["share"])) < 1e-12
    result[ref["band"]] = {**metrics(part), "share": d/total}
rh = [r for r in read("rh_scores.csv") if r["split"] == "Z"]
for humidity in [0, 45, 80]:
    cases = [r for r in rh if int(r["RH"]) == humidity]
    t, e = [mean(float(r[m]) for r in cases) for m in pair]
    result[f"RH{humidity}"] = {"n": len(cases), "Tweedie": t, "ET20": e,
                               "gain": 1-e/t, "q": [float(r["q"]) for r in cases]}
assert len({r["group"] for r in rh}) == 2
assert all(float(r["ET20"]) > float(r["Tweedie"]) for r in rh)
(here / "domain.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

assert [hits[f'shared_selections_{s}'] for s in seeds]==[26,29,29]
for seed in seeds:
    for k in ('Tweedie','ET20','twoStage','SVR','qTree'):
        order=sorted(q,key=lambda i:-float(pred[i,seed][k]))
        assert float(pred[order[36],seed][k])>float(pred[order[37],seed][k])
        good=active.intersection(order[:37])
        if k in ('Tweedie','ET20','twoStage'):
            assert (len(good),len({group[i] for i in good}))==((12,5) if k=='twoStage' else (11,4))
print('PASS decision endpoints, loading-scale and humidity checks')
