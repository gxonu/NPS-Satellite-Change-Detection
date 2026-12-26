"""서버로 보낼 묶음 만들기: stage/kr (전체), stage/overseas (AI Hub 유래 데이터 제외)."""
import glob
import os
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = ROOT / "data/processed"
TIMM = ROOT / "weights/timm"
OPEN = {"linz": "tiles_v4", "linz_akl": "tiles_akl", "linz_akl22": "tiles_akl22", "valais": "tiles_valais"}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_symlink():
        dst.symlink_to(src)


for region in ("kr", "overseas"):
    s = HERE / "stage" / region
    link(ROOT / "src", s / "src")
    for f in ("__init__.py", "score.py"):
        link(ROOT / "scripts" / f, s / "scripts" / f)
    for f in ("requirements.txt", "remote_run.sh"):
        link(HERE / f, s / f)
    link(TIMM, s / "timm")
    link(P / "bflair_171", s / "data/processed/bflair_171")
    (s / "data/processed/index_v4").mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(P / "index_v4/train_index_v4*.csv")):
        t = pd.read_csv(f)
        if region == "overseas":
            t = t[t["source"].isin(OPEN)]
        t.to_csv(s / "data/processed/index_v4" / Path(f).name.replace(" (1)", ""), index=False)
link(P / "trainset_v4.zip", HERE / "stage/kr/data/processed/trainset_v4.zip")
link(P / "valset_v4.zip", HERE / "stage/kr/data/processed/valset_v4.zip")

dst = HERE / "stage/overseas/data/processed/trainset_v4.zip"
if not dst.exists():
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(P / "trainset_v4.zip") as a, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as b:
        for n in a.namelist():
            if n.split("/")[0] in OPEN.values() and not n.endswith("/"):
                b.writestr(n, a.read(n))
    os.replace(tmp, dst)
names = set(zipfile.ZipFile(dst).namelist())
print("overseas 최상위 폴더", sorted({n.split("/")[0] for n in names}), "파일", len(names))
for f in sorted((HERE / "stage/overseas/data/processed/index_v4").glob("*.csv")):
    t = pd.read_csv(f)
    miss = sum(f"{r}/{k}.png" not in names for r in t["rel"] for k in ("pre", "post", "building", "tree"))
    print(f.name, len(t), sorted(t["source"].unique()), "누락", miss)
