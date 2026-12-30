#!/bin/bash
# where do the instructions go? by function, then by source line
cd "$(dirname "$0")"
CARGO_PROFILE_PROF_LTO=off RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --profile prof --target-dir .bench/t 2>&1 | grep -E ^error
valgrind --tool=callgrind --callgrind-out-file=/tmp/cg .bench/t/prof/catan tick boards/mesa.txt --reps 1 --games 512 >/dev/null 2>&1
python3 - <<'P'
import re,collections
fn=collections.Counter();ln=collections.Counter();cur=None;fl=None;names={};files={};skip=False;tot=0
def nm(d,s):
    m=re.match(r"\((\d+)\)(?: (.*))?",s)
    if m.group(2):d[m.group(1)]=m.group(2)
    return d.get(m.group(1),"?")
line=0
for l in open('/tmp/cg'):
    l=l.rstrip()
    if l.startswith("fn="):cur=nm(names,l[3:])
    elif l.startswith(("fl=","fi=","fe=")):fl=nm(files,l[3:])
    elif l.startswith("cfn="):nm(names,l[4:])
    elif l.startswith(("cfi=","cfl=")):nm(files,l[4:])
    elif l.startswith("calls="):skip=True
    elif re.match(r"^[+\-*\d]",l):
        a=l.split();x=a[0]
        line=line if x=="*" else line+int(x) if x[0] in "+-" else int(x)
        if skip:skip=False;continue
        c=int(a[1]);fn[cur]+=c;ln[(fl,line)]+=c;tot+=c
print(f"{tot/512/1000:.1f}k instructions per game")
for k,c in fn.most_common(14):print(f"{100*c/tot:5.1f}%  {k[-60:]}")
print()
src={}
for (f,n),c in ln.most_common(28):
    t=""
    try:
        src.setdefault(f,open(f).read().split("\n"));t=src[f][n-1].strip()[:110]
    except Exception:pass
    print(f"{100*c/tot:5.1f}%  {f.split('/')[-1]}:{n}  {t}")
P
