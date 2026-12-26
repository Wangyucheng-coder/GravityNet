"""Separate odd and even mesh checks of the 3D variable-frame generator."""
from adm_flow import record, psutil
from adaptive_box import Full, collapse_test, hessian_test, nonlinear


def run():
    out=[]
    for n,r in [(7,2),(8,3),(10,4)]:
        if psutil.virtual_memory().available < 3*1024**3:
            raise RuntimeError("Less than 3 GiB available for the next grid.")
        f=Full(n,r)
        # For these grids floor(n/2)-1 is also the order of the reference line code.
        a=collapse_test(f)
        b=hessian_test(f)
        print("checked",n,a,b,flush=True)
        assert a["vector_field_difference"] < 1e-7 and a["density_difference"] < 1e-7
        assert b["largest"] < 2.e-6
        rows = [nonlinear(f,"shear",8,.1),nonlinear(f,"tensor",8,.16)]
        if n==8:
            rows.append(nonlinear(f,"tensor",16,.16))
        print("integrated",n,rows,flush=True)
        out.append(dict(line=a,flat=b,trajectories=rows))
    return dict(samples=out)


if __name__=="__main__":
    record("adaptive_refine",run,("staggered.py","triaxial.py","local_frames.py",
                                  "adaptive_line.py","adaptive_box.py"))
