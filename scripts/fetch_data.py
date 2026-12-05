"""Download the public Pantheon+ distances and the full statistical + systematic covariance matrix.

Source: https://github.com/PantheonPlusSH0ES/DataRelease (Scolnic et al. 2022; Brout et al. 2022).
The covariance (~33 MB) is not stored in this repository.
"""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/"
FILES = {"PantheonPlusSH0ES.dat": "Pantheon%2BSH0ES.dat",
         "PantheonPlusSH0ES_STAT+SYS.cov": "Pantheon%2BSH0ES_STAT%2BSYS.cov"}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    for local, remote in FILES.items():
        if not (out / local).exists():
            print("downloading", local)
            urlretrieve(BASE + remote, out / local)
    print("done:", sorted(p.name for p in out.iterdir()))
