import sys,array,heapq
from collections import OrderedDict,defaultdict
a=array.array('H',open(sys.argv[1],'rb').read())
k=[a[i]*256+a[i+1] for i in range(0,len(a),2)]; n=len(k); T=n//320
print('tokens',T,'unique',len(set(k)))
w=int(T*0.25)*320
def lru(c):
    d=OrderedDict();m=0
    for i,x in enumerate(k):
        if x in d: d.move_to_end(x)
        else:
            if i>=w:m+=1
            if len(d)>=c:d.popitem(last=False)
            d[x]=1
    return m/(n-w)
def clock(c,mx,ins):
    slot=[None]*c;sc=[0]*c;pos={};h=0;m=0
    for i,x in enumerate(k):
        s=pos.get(x)
        if s is not None: sc[s]=min(mx,sc[s]+1);continue
        if i>=w:m+=1
        while sc[h]>0: sc[h]-=1;h=(h+1)%c
        if slot[h] is not None: del pos[slot[h]]
        slot[h]=x;pos[x]=h;sc[h]=ins;h=(h+1)%c
    return m/(n-w)
def lfu(c,half):
    # decayed frequency: key=log2 score, lazily comparable
    import math
    g=math.log(2)/(half*320); S={};inn={};hp=[];m=0
    for i,x in enumerate(k):
        t=i*g
        s=S.get(x); s=t if s is None else (max(s,t)+math.log1p(math.exp(-abs(s-t))))
        S[x]=s
        if x not in inn:
            if i>=w:m+=1
            if len(inn)>=c:
                while True:
                    v,y=heapq.heappop(hp)
                    if y in inn:
                        if S[y]!=v: heapq.heappush(hp,(S[y],y));continue
                        del inn[y];break
            inn[x]=1;heapq.heappush(hp,(s,x))
    return m/(n-w)
def opt(c):
    nx=[0]*n;last={}
    for i in range(n-1,-1,-1): nx[i]=last.get(k[i],1<<60);last[k[i]]=i
    cur={};hp=[];m=0
    for i,x in enumerate(k):
        if x not in cur:
            if i>=w:m+=1
            if len(cur)>=c:
                while True:
                    v,y=heapq.heappop(hp)
                    if y in cur and cur[y]==-v: del cur[y];break
        cur[x]=nx[i];heapq.heappush(hp,(-nx[i],x))
    return m/(n-w)
for c in map(int,sys.argv[2].split(',')):
    print(c,'lru %.4f'%lru(c),'clk15/1 %.4f'%clock(c,15,1),'clk3/1 %.4f'%clock(c,3,1),'clk15/0 %.4f'%clock(c,15,0),'lfu32 %.4f'%lfu(c,32),'lfu64 %.4f'%lfu(c,64),'lfu128 %.4f'%lfu(c,128),'lfu300 %.4f'%lfu(c,300),'opt %.4f'%opt(c),flush=True)
import math
def ltwo(c,frac,win):
    # segmented LRU: probation + protected
    A=OrderedDict();B=OrderedDict();pc=int(c*frac);m=0
    for i,x in enumerate(k):
        if x in B: B.move_to_end(x)
        elif x in A:
            del A[x];B[x]=1
            if len(B)>pc:
                y,_=B.popitem(last=False);A[y]=1
        else:
            if i>=w:m+=1
            if len(A)+len(B)>=c:(A if A else B).popitem(last=False)
            A[x]=1
    return m/(n-w)
def lru2(c,alpha):
    # evict max of blend: age + alpha*gap EMA
    last={};gap={};inn={};hp=[];m=0
    for i,x in enumerate(k):
        g0=gap.get(x)
        if x in last:
            g=(i-last[x])/320; g0=g if g0 is None else 0.5*g0+0.5*g
        else: g0=40.
        gap[x]=g0;last[x]=i
        pr=i/320-alpha*min(g0,60)
        if x not in inn:
            if i>=w:m+=1
            if len(inn)>=c:
                while True:
                    v,y=heapq.heappop(hp)
                    if inn.get(y)==v: del inn[y];break
        inn[x]=pr;heapq.heappush(hp,(pr,x))
    return m/(n-w)
for c in map(int,sys.argv[2].split(',')):
    print(c,*['clk%d %.4f'%(q,clock(c,q,1)) for q in (1,2)],*['lfu%d %.4f'%(h,lfu(c,h)) for h in (8,16)],*['slru%.1f %.4f'%(f,ltwo(c,f,0)) for f in (.3,.5,.7,.85)],*['gap%.2f %.4f'%(al,lru2(c,al)) for al in (.1,.25,.5,1.,2.)],flush=True)
