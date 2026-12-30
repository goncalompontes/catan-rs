#!/bin/bash
# ./ab.sh "what I changed" [keep]
#   build, run best-so-far and new alternately (paired medians), count instructions,
#   check that every game still ends identically, append to bench.log.
#   keep = make it the new best if results are identical. NEWREF=1 accepts changed results on purpose.
cd "$(dirname "$0")"; mkdir -p .bench
export CARGO_PROFILE_RELEASE_LTO=${LTO:-off} RUSTFLAGS="${FLAGS:--C target-cpu=x86-64-v3}"
cargo build --release --target-dir .bench/t $CARGOARGS 2>&1 | grep -E "^(error|warning)" -A7 && exit 1
N=${BIN:-.bench/t/release/catan}
[ -f .bench/best ] || { cp $N .bench/best; echo "first run: saved as best"; }
python3 - "$1" "$2" "$N" <<'P'
import subprocess as S,sys,os,shutil,time,re,statistics as st
def tick(b): x=S.run([b,"tick","boards/mesa.txt","--reps","3"],capture_output=True,text=True).stdout.split(); return float(x[0]),x[1]
def ir(b):
    r=lambda n:int(re.search(r"refs:\s+([\d,]+)",S.run(["valgrind","--tool=cachegrind","--cache-sim=no","--cachegrind-out-file=/dev/null",b,"tick","boards/mesa.txt","--reps",str(n),"--games","128"],capture_output=True,text=True).stderr).group(1).replace(",",""))
    return (r(3)-r(1))/256
B,N=".bench/best",sys.argv[3]
p=[]
for i in range(24):
    if i%2: o=tick(B);n=tick(N)
    else: n=tick(N);o=tick(B)
    p.append((o,n))
a,b=st.median(x[0][0] for x in p),st.median(x[1][0] for x in p)
g=100*(st.median(x[0][0]/x[1][0] for x in p)-1)
same=p[0][0][1]==p[0][1][1]
try: i0,i1=ir(B),ir(N); irs=f"{i0/1000:6.1f} -> {i1/1000:6.1f}k instr"
except Exception: irs="instr n/a"
keep=sys.argv[2]=="keep" and g>0 and (same or os.environ.get("NEWREF"))
line=f"{a/1000:6.2f} -> {b/1000:6.2f} us/game {g:+6.1f}%  {irs}  {'same results' if same else 'RESULTS CHANGED'}  {'KEPT' if keep else '-   '}  {sys.argv[1]}"
print(line); open("bench.log","a").write(line+"\n")
if keep: shutil.copy(N,B)
P
