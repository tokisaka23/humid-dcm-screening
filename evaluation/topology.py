"""Post hoc topology diagnostic. Run audit.py first. No refits or outcome imports from archives."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "output" / "statistics"
F = ROOT / "results"
for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    os.environ[key] = str(HERE)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def canonical(x):
    return "/".join(sorted(x.split("/")))


meta = read(ROOT / "data/topology.csv")
truth = read(F / "z_truth.csv")
pred = read((ROOT/"output/refit" if os.environ.get("HUMID_ADSORPTION_REFIT")=="1" else F) / "z_predictions.csv")
dev = meta[meta.split.isin(["D", "V"])].topology.dropna()
z = meta[meta.split.eq("Z")].reset_index(drop=True)
assert z.row.equals(truth.row) and z.group.equals(truth.group)
z["active"] = truth.q.gt(1)
for k in ["Tweedie", "ET20"]:
    z[k] = np.mean([abs(pred[pred.seed.eq(s)][k].to_numpy() - truth.y.to_numpy()) for s in (17, 43, 71)], axis=0)
z["canonical"] = z.topology.map(canonical, na_action="ignore")
records = []
blocks = []


def summarize(chunk, key, mode, subset):
    unit = chunk.groupby("group").agg(
        block=(key, "first"), b=("Tweedie", "mean"), c=("ET20", "mean"),
        rows=("row", "size"), active=("active", "sum"))
    assert chunk.groupby("group")[key].nunique().max() <= 1
    unit["block"] = unit.block.fillna(unit.index.to_series())
    if mode == "groups":
        unit["block"] = unit.index
    table = unit.groupby("block").agg(groups=("rows","size"), rows=("rows","sum"), active=("active","sum"),
                                      b=("b","sum"), c=("c","sum")).reset_index()
    if mode != "groups":
        blocks.append(table.assign(key=key, subset=subset))
    b, c = table.b.to_numpy(), table.c.to_numpy()
    draws = np.random.default_rng(71).integers(len(table), size=(10000, len(table)))
    den = b[draws].sum(axis=1)
    num = c[draws].sum(axis=1)
    assert den.min() > 0
    lo, hi = np.quantile(1-num/den,[.025,.975])
    loo = 1-(c.sum()-c)/(b.sum()-b)
    records.append(dict(key=key, resampling=mode, subset=subset, rows=len(chunk), groups=len(unit),
                        blocks=len(table), largest_block_groups=table.groups.max(), active=chunk.active.sum(),
                        tweedie=b.sum()/len(unit), et20=c.sum()/len(unit), gain=1-c.sum()/b.sum(),
                        lo=lo, hi=hi, loo_min=loo.min(), loo_max=loo.max()))


for key, reference in [("topology", dev), ("canonical", dev.map(canonical))]:
    flags = {"matched": z[key].notna(), "seen_DV": z[key].isin(reference),
             "unseen_DV": z[key].notna() & ~z[key].isin(reference), "unassigned": z[key].isna()}
    for subset, mask in flags.items():
        summarize(z[mask], key, "groups", subset)
        if subset != "unassigned":
            summarize(z[mask], key, "topology", subset)
    # Full-set sensitivity retains known associations and treats groups with no
    # topology as separate blocks. A partially identified group inherits its one known label.
    summarize(z, key, "topology_plus_unassigned_groups", "all")
setframe = pd.DataFrame(records)
setframe.to_csv(HERE / "topology_diagnostics.csv", index=False, lineterminator="\n")
pd.concat(blocks).to_csv(HERE / "topology_blocks.csv", index=False, lineterminator="\n")
pd.testing.assert_frame_equal(setframe,read(F/"topology_diagnostics.csv"),rtol=2e-10,atol=2e-12)
print("PASS topology blocks and missing labels")
