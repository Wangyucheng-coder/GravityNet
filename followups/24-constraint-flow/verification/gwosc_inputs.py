"""Retrieve only the three public GWOSC files used in the single-event check."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import psutil

# Published checksums at https://gwosc.org/GW150914data/md5.txt
FILES = {
    'H-H1_LOSC_4_V2-1126259446-32.txt.gz': '30a842c8a69f2bc757c8a62f30342cca',
    'L-L1_LOSC_4_V2-1126259446-32.txt.gz': '4637eb4db39a7fa7d2adc60338068560',
    'GW150914_4_NR_waveform.txt': None,
}
SITES = ('https://gwosc.org/s/events/GW150914/', 'https://gwosc.org/GW150914data/')


def fetch_one(dest, name, expected):
    path=dest/name
    failures=[]
    for root in SITES:
        origin=root+name
        try:
            if path.is_file():
                raw=path.read_bytes()
                origin="cache"
            else:
                req=Request(origin, headers={'User-Agent':'GravityNet-GW150914-reproduction/1.0'})
                with urlopen(req, timeout=30) as stream:
                    end=urlparse(stream.geturl())
                    if end.scheme != 'https' or (end.hostname!='gwosc.org' and not end.hostname.endswith('.gwosc.org')):
                        raise ValueError("unexpected data host")
                    raw=stream.read(5*1024**2+1)
            if len(raw)>5*1024**2:
                raise ValueError("input exceeds file size limit")
            if expected is not None:
                if hashlib.md5(raw).hexdigest()!=expected:
                    raise ValueError("published byte checksum does not match")
                text=gzip.decompress(raw).decode("ascii")
                n=sum(1 for s in text.splitlines() if s.strip() and not s.startswith("#"))
                if n!=131072:
                    raise ValueError("strain sample count")
            else:
                values=[a.strip().split() for a in raw.decode("ascii").splitlines() if a.strip()]
                n=len(values)
                if n!=2769 or any(len(k)!=2 for k in values):
                    raise ValueError("waveform layout")
                first,last=float(values[0][0]),float(values[-1][0])
                if abs(first+.620404109)>1e-8 or abs(last-first-(n-1)/4096)>1e-8:
                    raise ValueError("waveform times")
            if not path.exists():
                with path.open('xb') as f:
                    f.write(raw)
            return dict(file=name, source=origin, sha256=hashlib.sha256(raw).hexdigest(),
                        md5=expected, bytes=len(raw), rows=n, earlier_failures=failures)
        except Exception as e:
            failures.append(dict(site=root,kind=type(e).__name__,description=str(e)[:120]))
    return dict(file=name, errors=failures)


def main():
    if os.name!='nt' or platform.node().split('.')[0].lower()!='accel':
        raise SystemExit("Bound to the designated ACCEL computer.")
    if len(sys.argv)!=2 or Path(sys.argv[1]).exists():
        raise SystemExit("Use a fresh receipt path.")
    if psutil.virtual_memory().available<3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    d=Path('gw150914_inputs')
    d.mkdir(exist_ok=True)
    start=time.perf_counter()
    rows=[fetch_one(d,name,expected) for name,expected in FILES.items()]
    payload=dict(host=platform.node(),python=platform.python_version(),
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 inputs=rows,complete=all("sha256" in r for r in rows),
                 resources=dict(wall_seconds=time.perf_counter()-start,
                                peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with open(sys.argv[1],"x",encoding="utf8",newline="\n") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.write("\n")
    print("GWOSC_RECEIPT",payload["complete"],rows)


if __name__=="__main__":
    main()
