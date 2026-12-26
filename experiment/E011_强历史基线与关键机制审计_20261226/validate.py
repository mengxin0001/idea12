from batch import *
def candidates():
 """等机会筛选简单和组合修复，避免按地名切换。"""
 for m in [H,R,'DirectObsOnly','SpatialKernel',sl,sl+':36',gp,gp+':68','Fixed','SLF_Decay','Trust']:
    yield m,m,{}
 for m in [H,sl,'SpatialKernel','Joint','Equal']:
    yield m+'Guard',m,dict(gate=True,exploit=True)
 for m in [H,sl,'Joint']:
    yield m+'Quiet',m,dict(gate=True,exploit=True,noobs=True,lock=.5)
if __name__=='__main__':run('val',[(o,27200+i) for i,o in enumerate(orders)],list(candidates()))
