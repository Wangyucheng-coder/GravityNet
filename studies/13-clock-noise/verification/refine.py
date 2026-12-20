"""Refine the same inputs without changing Hamiltonians, tolerances or readouts."""
from probegrid2 import *
if __name__=='__main__':
    if Path('refine.json').exists():raise FileExistsError('Fresh directory')
    print("REFINE",os.getpid(),flush=True)
    if psutil.virtual_memory().available<9*2**30:raise MemoryError()
    prev=json.loads(Path('probegrid2.json').read_bytes())
    assert prev['volume_constant']==-6
    for key,ref in prev['files'].items():assert digest(key)==ref
    out=[]
    for n in (16,28,32,36):
        gc.collect()
        if n==36 and (psutil.virtual_memory().available<9*2**30 or getattr(psutil.Process().memory_info(),'peak_wset',0)>5*2**30):break
        r=grid(n);out.append(r)
        if n==16:
            base=next(v for v in prev['rows'] if v[0]==16)
            error=max(abs(x-y) for i in (1,2) for x,y in zip(r[i],base[i]))
            assert error<1.e-10
    final=out[-1]
    rel=abs(final[2][0]/final[3]-1)
    sat=rel<.1 and abs(final[1][0])<abs(out[-2][1][0])
    print("REL",rel,sat,flush=True)
    save('refine',dict(agreement=error,volume_constant=-6,satisfied=sat,relative=rel,
                rows=out,columns=prev['columns'],subcolumns=prev['subcolumns'],torch=str(t.__version__)),
                ('corner.py','link_core.py','probegrid2.py','probegrid2.json'))
