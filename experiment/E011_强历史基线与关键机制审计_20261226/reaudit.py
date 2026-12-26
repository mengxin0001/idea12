"""只读复用E010物理验算，将所有输出重定向到E011。"""
from base11 import *
import verify_e010 as verification
verification.D=X
if __name__=='__main__':
 for city in cities:
    verification.audit(city)
    print(city,'复算完成',flush=True)
