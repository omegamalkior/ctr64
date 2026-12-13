"""Read-only Extreme-G archive triage. Never starts an emulator or reads core.log."""
from pathlib import Path
from collections import Counter
import re,sys,os,json
GROUP = re.compile(r'(?:hu|fx2?|ndd|ndl|dh|dg|nwr|ns|nt4|lp|n[bt]|bis)-\d+|lib-r[ab]-xg|ra-r4[a-z0-9]*-n3ds')
ROM=b'sdmc:/3ds/ctr64/roms/Extreme-G.z64'
ROW=re.compile(rb'^t (\d+) fps ([0-9.]+) .*?images ([0-9.]+) ',re.M)
MAX_RUNS=350
FILE_LIMIT=32768
TAIL=2048

def snapshot(section):
    def take(pattern,base=10):
        m=re.search(pattern,section)
        return tuple(int(x,base) for x in m.groups()) if m else ()
    tasks=take(rb'rsp tasks gfx (\d+) audio (\d+)')
    queue=take(rb'gfx put (\d+) got (\d+) dlists put (\d+) got (\d+) taken (\d+)')
    ai=take(rb'events SP \d+ DP \d+ VI (\d+) SI \d+ PI \d+ AI (\d+)')
    tick=take(rb' next [\da-f]+ count ([\da-f]+)',16)
    if tasks and queue and ai and tick:
        return tasks+queue+ai+tick

def analyze(raw):
    rows=list(ROW.finditer(raw))
    if not rows:return None
    end=int(rows[-1][1])
    zero=[]
    for match in rows[::-1]:
        if int(match[1])!=end-len(zero) or float(match[3]):break
        zero.append(match)
    if len(zero)<3 or int(zero[-1][1])<=10:return None
    first=int(zero[-1][1])
    if not any(float(m[3]) for m in rows[:-len(zero)]):return None
    samples=[]
    for i,m in enumerate(rows):
        t=int(m[1])
        if t<first:continue
        snap=snapshot(raw[m.end():rows[i+1].start() if i+1<len(rows) else None])
        if snap:samples.append((t,*snap))
    result=dict(first=first,last=end,zero=len(zero),kind='insufficient counters')
    if len(samples)<2:return result
    # t, graphics, audio, queue put, got, display lists put, got, taken, VI, AI, CP0 Count
    x,y=samples[0],samples[-1]
    dg,da,dq,dd=[y[j]-x[j] for j in (1,2,3,7)]
    if dg>0 and dd>0:kind='graphics progressing'
    elif dg==0 and dd==0 and da>0:kind='graphics flat'
    elif dg==da==dd==0 and dq>0:kind='both task counts flat'
    else:kind='mixed'
    pairs=[(a,b) for a,b in zip(samples,samples[1:]) if b[0]==a[0]+1 and b[3]>a[3]]
    result.update(kind=kind,times=[v[0] for v in samples],gfx=[x[1],y[1]],audio=[x[2],y[2]],
                  queue=[x[3],y[3]],consumed=[x[7],y[7]],vi_ai=[list(v[8:10]) for v in samples],
                  ticks_per_queued_command=[round(((b[10]-a[10])&0xffffffff)/(b[3]-a[3]),2) for a,b in pairs])
    return result

def scan(root,verify=False):
    samples=0
    flags={}
    ctrl=Counter()
    groups=Counter()
    full=fast=0
    for folder in sorted(root.iterdir()):
        if not GROUP.fullmatch(folder.name) or folder.is_symlink():continue
        sd=folder/'save/Azahar/sdmc'
        d=sd/'3ds/ctr64'
        try:
            for path in (d/'autoboot.txt',sd/'retroarch/autoload.txt'):
                with path.open('rb') as f:
                    if f.read(128).strip()!=ROM:break
            else:
                with (d/'stats.log').open('rb') as f:
                    size=f.seek(0,2)
                    if not 0<size<=FILE_LIMIT:continue
                    f.seek(max(0,size-TAIL))
                    tail=f.read(TAIL)
                    final=ROW.findall(tail)
                    if not final:continue
                    if samples>=MAX_RUNS:raise ValueError("archive sample budget")
                    samples+=1
                    need=float(final[-1][2])==0
                    fast+=len(tail)+(size-len(tail) if need else 0)
                    full+=size
                    if need or verify:
                        f.seek(0)
                        data=f.read(size-len(tail))+tail
                        rec=analyze(data)
                        if rec:
                            if not need:raise AssertionError('suffix missed a case')
                            flags[folder.name]=rec
                        if verify:
                            rows=list(ROW.finditer(data))
                            if any(int(m[1])<=10 and not float(m[3]) for m in rows):ctrl['early_zero']+=1
                            for j,m in enumerate(rows[:-1]):
                                if int(m[1])==20 and float(m[3])>0:
                                    snap=snapshot(data[m.end():rows[j+1].start()])
                                    if snap:ctrl['positive_t20_AI_'+str(snap[8])]+=1
                    groups[folder.name.split('-')[0]]+=1
        except FileNotFoundError: continue
    return dict(runs=samples,groups=dict(groups),flags=flags,control=dict(ctrl),
                full_bytes=full,suffix_first_bytes=fast)
if __name__=='__main__':
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    result=scan(Path(sys.argv[1]),'--verify' in sys.argv)
    payload=json.dumps(result,indent=2)
    if len(payload)>16384:raise ValueError("output budget")
    print(payload)
