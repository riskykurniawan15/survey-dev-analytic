from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
d = pd.read_csv(BASE / "data/olah/responden_2021_2026.csv.gz", low_memory=False)
N_MIN = 30


def indeks_gaji(x: pd.DataFrame) -> pd.Series:
    """Median gaji mode / median gaji semua mode di negara yang sama x 100, dirata-rata berbobot n mode."""
    g = x.dropna(subset=["Mode", "Gaji"])
    semua = g.groupby("Negara").Gaji.agg(["median", "size"]).rename(columns={"median": "m_all", "size": "n_all"})
    per = g.groupby(["Negara", "Mode"]).Gaji.agg(["median", "size"]).reset_index().join(semua, on="Negara")
    per = per[(per["size"] >= N_MIN)]
    per["idx"] = per["median"] / per["m_all"] * 100
    return per.groupby("Mode").apply(lambda t: (t.idx * t["size"]).sum() / t["size"].sum())


rows = []
for t, x in d.groupby("Tahun"):
    m = x.dropna(subset=["Mode"])
    pangsa = m.Mode.value_counts(normalize=True) * 100
    s = m.dropna(subset=["JobSat"])
    puas = s.groupby("Mode").JobSat.apply(lambda v: (v >= 7).mean() * 100) if len(s) else pd.Series(dtype=float)
    kurang = s.groupby("Mode").JobSat.apply(lambda v: (v <= 4).mean() * 100) if len(s) else pd.Series(dtype=float)
    ig = indeks_gaji(x)
    for mode in ["Kantor", "Hybrid", "Remote"]:
        rows.append({"Tahun": t, "Mode": mode, "K1 %puas": puas.get(mode), "K2 %kurang": kurang.get(mode),
                     "K3 indeks gaji": ig.get(mode), "K4 pangsa %": pangsa.get(mode)})
out = pd.DataFrame(rows).set_index(["Tahun", "Mode"]).round(1)
pd.set_option("display.width", 160)
print(out.dropna(how="all"))
