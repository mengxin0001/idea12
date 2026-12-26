"""E003: 原生RT双端资产，E001/E002只读；CPU默认，可显式选择GPU。"""
import os, argparse, json, hashlib, time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import mitsuba as mi
if os.getenv('E003_GPU')!='1': mi.set_variant('llvm_ad_mono_polarized')
from sionna.rt import load_scene, PlanarArray, PathSolver, Transmitter, Receiver
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/e001'; OUT=ROOT/'data/e003'
FLOOR=-180.; SAMPLES=65536

def visible(scene,u,v):
    """对任意配对三维线段做精确遮挡测试，留3厘米交点余量。"""
    d=v-u
    r=np.linalg.norm(d,axis=1)
    ray=mi.Ray3f(mi.Point3f(*[mi.Float(x) for x in u.T]),mi.Vector3f(*[mi.Float(x) for x in (d/np.maximum(r[:,None],1e-8)).T]))
    ray.maxt=mi.Float(r-.03)
    return ~np.asarray(scene.mi_scene.ray_test(ray))
def solve(s,users,targets,samples=0,chunk=0):
    """显式几何光学。探测立面，镜像法验证一跳反射及其余两段净空。"""
    gains=[];los=[]
    k=np.arange(256)+.5
    z=1-2*k/len(k)
    a=k*2.39996323
    dirs=np.c_[np.cos(a)*np.sqrt(1-z*z),np.sin(a)*np.sqrt(1-z*z),z]
    import drjit as dj
    for num,p in enumerate(users):
        if num%10==0:dj.flush_malloc_cache()
        u=np.broadcast_to(p,targets.shape).copy()
        v=targets
        direct=visible(s,u,v)
        los.append(direct)
        power=direct/np.sum((v-p)**2,1)
        o=np.tile(p,(len(dirs),1))
        ray=mi.Ray3f(mi.Point3f(*[mi.Float(x) for x in o.T]),mi.Vector3f(*[mi.Float(x) for x in dirs.T]))
        hit=s.mi_scene.ray_intersect(ray)
        n=np.asarray(hit.n).T.astype(float)
        r=np.asarray(hit.p).T.astype(float)
        ok=np.asarray(hit.is_valid())&(np.asarray(hit.t)<250)
        n=n[ok];r=r[ok]
        n*=np.where(((p-r)*n).sum(1)>0,1.,-1.)[:,None]
        gap=((p-r)*n).sum(1)
        _,idx=np.unique(np.round(np.c_[n,gap],3),axis=0,return_index=True)
        n=n[idx];gap=gap[idx]
        image=p-2*gap[:,None]*n
        h=(v-p)@n.T+gap
        j,i=np.where(h>.05)
        b=image[i]+(v[j]-image[i])*(gap[i]/(gap[i]+h[j,i]))[:,None]
        # 验证交点确有建筑表面，而非无限延伸的平面。
        exist=~visible(s,b+.08*n[i],b-.08*n[i])
        valid=exist&visible(s,u[j],b)&visible(s,v[j],b)
        np.add.at(power,j[valid],.25/np.sum((v[j[valid]]-image[i[valid]])**2,axis=1))
        gains.append(10*np.log10(np.maximum(1e-18,power*(299792458/3.5e9/(4*np.pi))**2)))
    return np.array(gains),np.array(los),None


