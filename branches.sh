#!/bin/bash
# mispredicted branches by source line (cachegrind's simulated predictor: relative, not absolute)
cd "$(dirname "$0")"
valgrind --tool=callgrind --branch-sim=yes --callgrind-out-file=/tmp/cb .bench/t/prof/catan tick boards/mesa.txt --reps 1 --games 512 >/dev/null 2>&1
python3 - <<'P'
import re,collections
ln=collections.Counter();fn=collections.Counter();names={};files={};skip=False;ev=[];line=0;fl=cur=None
def nm(d,s):
    m=re.match(r"\((\d+)\)(?: (.*))?",s)
    if m.group(2):d[m.group(1)]=m.group(2)
    return d.get(m.group(1),"?")
for l in open('/tmp/cb'):
    l=l.rstrip()
    if l.startswith("events:"):ev=l.split()[1:]
    elif l.startswith("fn="):cur=nm(names,l[3:])
    elif l.startswith(("fl=","fi=","fe=")):fl=nm(files,l[3:])
    elif l.startswith("cfn="):nm(names,l[4:])
    elif l.startswith(("cfi=","cfl=")):nm(files,l[4:])
    elif l.startswith("calls="):skip=True
    elif re.match(r"^[+\-*\d]",l):
        a=l.split();x=a[0];line=line if x=="*" else line+int(x) if x[0] in "+-" else int(x)
        if skip:skip=False;continue
        v=dict(zip(ev,map(int,a[1:])));c=v.get("Bcm",0)+v.get("Bim",0);ln[(fl,line)]+=c;fn[cur]+=c
t=sum(ln.values());print(f"{t/512:.0f} mispredicts per game")
for k,c in fn.most_common(7):print(f"{c/512:6.0f}  {k[-50:]}")
print()
for (f,n),c in ln.most_common(26):
    try:s=open(f).read().split("\n")[n-1].strip()[:120]
    except Exception:s=""
    print(f"{c/512:6.1f}  {f.split('/')[-1]}:{n}  {s}")
P
