"""Download the public data: Pantheon+ supernova distances with their full covariance, and DESI DR2 BAO distances.

Sources: https://github.com/PantheonPlusSH0ES/DataRelease (Scolnic et al. 2022; Brout et al. 2022)
         https://github.com/CobayaSampler/bao_data (DESI Collaboration 2025, arXiv:2503.14738, Table IV)
The Pantheon+ covariance (~33 MB) and the DESI files are not stored in this repository.
"""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/"
FILES = {"PantheonPlusSH0ES.dat": "Pantheon%2BSH0ES.dat",
         "PantheonPlusSH0ES_STAT+SYS.cov": "Pantheon%2BSH0ES_STAT%2BSYS.cov"}
DESI_BASE = "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/"
DESI_FILES = ("desi_gaussian_bao_ALL_GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt")

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    urls = {local: BASE + remote for local, remote in FILES.items()} | {name: DESI_BASE + name for name in DESI_FILES}
    for local, url in urls.items():
        if not (out / local).exists():
            print("downloading", local)
            urlretrieve(url, out / local)
    print("done:", sorted(p.name for p in out.iterdir()))
