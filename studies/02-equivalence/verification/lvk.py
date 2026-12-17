"""Small, read-only range client for the LVK public release.
No extraction to arbitrary names and no execution of downloaded code.
"""
from pathlib import Path
import urllib.request, zipfile, re, hashlib, io, collections, sys
URL="https://zenodo.org/records/21403342/files/MDR.zip?download=1"
SIZE=23989026245
def part(start,stop):
    assert 0<=start<stop<=SIZE and stop-start<=4000000
    headers={"Range":f"bytes={start}-{stop-1}","User-Agent":"GravityNet-research/1.0 public catalogue"}
    req=urllib.request.Request(URL,headers=headers)
    with urllib.request.urlopen(req,timeout=45) as a:
        assert a.status==206 and a.getheader("Content-Range")==f"bytes {start}-{stop-1}/{SIZE}", (a.status,a.getheader('Content-Range'))
        data=a.read(stop-start+1)
        assert len(data)==stop-start
        return data

class Remote:
    def __init__(self):
        self.i=0
        p=Path('central_4.bin')
        if not p.exists():
            z=part(SIZE-1048576,SIZE)
            assert z[-22:-18]==b"PK\x05\x06"
            p.write_bytes(z)
        self.tail=p.read_bytes()
        self.lo=SIZE-len(self.tail)
    def seekable(self): return True
    def tell(self): return self.i
    def seek(self,n,w=0):
        self.i=([0,self.i,SIZE][w]+n)
        if self.i<0: raise OSError("before start")
        return self.i
    def read(self,n=-1):
        i=self.i
        j=SIZE if n<0 else min(i+n,SIZE)
        if j<=i:return b""
        z=self.tail[i-self.lo:j-self.lo] if i>=self.lo else part(i,j)
        self.i=j
        return z
def directory():
    with zipfile.ZipFile(Remote()) as f:
        return f.infolist()
def member(entry, pad=256):
    assert entry.compress_size<3999000 and entry.file_size<25000000
    pos=entry.header_offset
    block=part(pos,min(pos+entry.compress_size+len(entry.filename.encode())+pad,SIZE))
    import copy
    inf=copy.copy(entry)
    inf.header_offset=0
    if hasattr(inf,"_end_offset"): inf._end_offset=None
    with zipfile.ZipFile(Remote()) as f:
        old=f.fp
        f.fp=io.BytesIO(block)
        try: return f.read(inf)
        finally:f.fp=old

import time, os, json, zlib
def chosen(which):
    suffix={"a4":"alpha_4p0","mg":"mg","a0":"alpha_0p0"}[which]
    kinds=[f for f in directory() if f.filename.endswith('_pdf.dat') and '/pdfs/GWTC-' in f.filename and '_'+suffix+'_' in f.filename]
    sel=[f for f in kinds if "GW231123" not in f.filename and "GW230518" not in f.filename]
    assert len(sel)==83 and sum('/GWTC-3/' in x.filename for x in sel)==43,(len(kinds),len(sel))
    return sorted(sel,key=lambda f:f.filename)

def name(entry):
    k=entry.filename.rsplit('/',1)[-1]
    assert re.fullmatch(r'mdr_GW[A-Za-z0-9_]+_pdf\.dat',k)
    return k
def save_entry(entry):
    path=Path('public')/name(entry)
    if path.exists():
        data=path.read_bytes()
        assert len(data)==entry.file_size and (zlib.crc32(data)&0xffffffff)==entry.CRC
        return data
    for attempt in range(3):
        try:
            data=member(entry)
            if b'\x00' in data: raise ValueError("Non-text member")
            assert len(data)==entry.file_size and (zlib.crc32(data)&0xffffffff)==entry.CRC
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(data)
            tmp.replace(path)
            return data
        except Exception as e:
            print('RETRY',path.name,attempt,type(e).__name__,str(e)[:110],flush=True)
            if attempt==2:raise
            delay=max(int(e.headers.get("Retry-After","0")),45) if getattr(e,"code",0)==429 else 4*(attempt+1)
            time.sleep(delay)

def download(which):
    start=time.perf_counter()
    es=chosen(which)
    Path("public").mkdir(exist_ok=True)
    sys.stdout.reconfigure(line_buffering=True)
    print("FILES",which,len(es),sum(x.compress_size for x in es),os.getpid())
    for i,e in enumerate(es):
        data=save_entry(e)
        if i==0:
            print('SCHEMA',data[:114],len(data.splitlines()),data.splitlines()[1][:100])
        if (i+1)%10==0 or i+1==len(es): print('SAVED',i+1,round(time.perf_counter()-start,2))
    manifest={name(e):[e.file_size,e.CRC,hashlib.sha256((Path("public")/name(e)).read_bytes()).hexdigest()] for e in es}
    raw=(json.dumps(manifest,sort_keys=True,indent=1)+"\n").encode('ascii')
    file=Path('manifest_'+which+'.json')
    if file.exists(): assert file.read_bytes()==raw
    else: file.write_bytes(raw)
    print("MANIFEST",which,len(raw),hashlib.sha256(raw).hexdigest())
if __name__=="__main__":
    for t in sys.argv[1:]: download(t)
