from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
d = pd.read_csv(BASE / "data/olah/responden_2021_2026.csv.gz", low_memory=False)
pd.set_option("display.width", 200)

print("== Pangsa mode kerja (% dari yang menjawab)")
m = d.dropna(subset=["Mode"])
print((pd.crosstab(m.Tahun, m.Mode, normalize="index") * 100).round(1).assign(n=m.groupby("Tahun").size()))

s = d.dropna(subset=["JobSat"])
print("\n== Kepuasan per tahun x mode: % puas (>=7) | % kurang puas (<=4) | n")
g = s.dropna(subset=["Mode"]).groupby(["Tahun", "Mode"]).JobSat
print(pd.DataFrame({"%puas": (g.apply(lambda x: (x >= 7).mean() * 100)).round(1),
                    "%kurang": (g.apply(lambda x: (x <= 4).mean() * 100)).round(1),
                    "rata2": g.mean().round(2), "n": g.size()}).unstack("Mode"))
print("Semua mode:", s.groupby("Tahun").JobSat.apply(lambda x: round((x >= 7).mean() * 100, 1)).to_dict())

print("\n== Median gaji USD per tahun x mode (gabungan negara)")
print(d.dropna(subset=["Mode", "Gaji"]).pivot_table(index="Tahun", columns="Mode", values="Gaji", aggfunc="median").round(0))

print("\n== Selisih gaji Kantor vs Remote DALAM negara yang sama (median rasio, negara n>=30 per mode), 2022-2026")
g = d.dropna(subset=["Mode", "Gaji"])
med = g.groupby(["Tahun", "Negara", "Mode"]).Gaji.agg(["median", "size"]).reset_index()
med = med[med["size"] >= 30].pivot_table(index=["Tahun", "Negara"], columns="Mode", values="median").dropna(subset=["Kantor", "Remote"])
print((med.Kantor / med.Remote).groupby("Tahun").agg(["median", "count"]).round(3))

print("\n== Contoh negara 2025-2026: median gaji per mode")
for neg in ["United States of America", "Germany", "India", "Indonesia"]:
    x = g[(g.Negara == neg) & (g.Tahun >= 2025)].groupby(["Tahun", "Mode"]).Gaji.agg(["median", "size"]).round(0)
    print(neg, x.to_dict("index"))

print("\n== Pemakaian AI (% yang menjawab)")
print(d.dropna(subset=["PakaiAI"]).groupby("Tahun").PakaiAI.agg(lambda x: round(x.mean() * 100, 1)))
print(d.dropna(subset=["PakaiAI", "Mode"]).pivot_table(index="Tahun", columns="Mode", values="PakaiAI", aggfunc="mean").mul(100).round(1))
