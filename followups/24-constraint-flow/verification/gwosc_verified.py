"""Retrieve the GWOSC 32 second V2 text data with the Windows HTTPS client."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import psutil
from gwosc_inputs import FILES,SITES


def sources(name, md):
    cache=Path("gw150914_inputs")/name
    errors=[]
    for site in SITES:
        origin=site+name
        try:
            if cache.exists():
                b=cache.read_bytes()
                origin="cache"
            else:
                x=subprocess.run(["curl.exe","--disable","--fail","--silent","--show-error",
                                  "--location","--max-redirs","4","--max-filesize","5242880",
                                  "--proto","=https","--proto-redir","=https","--max-time","55",origin],
                                 capture_output=True,timeout=65)
                if x.returncode!=0:
                    errors.append(dict(site=site,curl_exit=x.returncode))
                    continue
                b=x.stdout
            if len(b)>5242880:
                raise ValueError("size")
            if md:
                if hashlib.md5(b).hexdigest()!=md:
                    raise ValueError("published checksum mismatch")
                raw=gzip.decompress(b).decode("ascii")
                rows=[s for s in raw.splitlines() if s.strip() and not s.startswith("#")]
                if len(rows)!=131072:
                    raise ValueError("row count "+str(len(rows)))
            else:
                rows=[r.split() for r in b.decode('ascii').splitlines() if r.strip()]
                if len(rows)!=2769 or any(len(a)!=2 for a in rows):
                    raise ValueError("waveform row count "+str(len(rows)))
                t=[float(r[0]) for r in rows]
                if abs(t[0]+.620404109)>1e-8 or max(abs(t[i]-t[0]-i/4096) for i in range(len(t)))>1e-9:
                    raise ValueError("template timing")
            if not cache.exists():
                with cache.open('xb') as f:
                    f.write(b)
            return dict(file=name,url=origin,bytes=len(b),md5=md,rows=len(rows),
                        sha256=hashlib.sha256(b).hexdigest(),previous=errors)
        except Exception as e:
            errors.append(dict(site=site,what=type(e).__name__,info=str(e)[:80]))
    return dict(file=name,failed=errors)


def main():
    if os.name!='nt' or platform.node().split('.')[0].lower()!='accel':
        raise SystemExit("Evidence retrieval is bound to ACCEL.")
    if len(sys.argv)!=2 or Path(sys.argv[1]).exists():
        raise SystemExit("Use a new receipt path.")
    if psutil.virtual_memory().available<3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    start=time.perf_counter()
    Path("gw150914_inputs").mkdir(exist_ok=True)
    files=[sources(k,v) for k,v in FILES.items()]
    out=dict(host=platform.node(),python=platform.python_version(),
             code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             dependencies={"gwosc_inputs.py":hashlib.sha256(Path(__file__).with_name("gwosc_inputs.py").read_bytes()).hexdigest()},
             inputs=files,complete=all("sha256" in z for z in files),
             resources=dict(wall_seconds=time.perf_counter()-start,peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with open(sys.argv[1],"x",encoding="utf8",newline="\n") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print("GW26RECEIPT",out["complete"])


if __name__=="__main__":
    main()
