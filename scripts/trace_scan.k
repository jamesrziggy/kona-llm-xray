/ trace_scan.k - Offline real C Kona converge-roll gravity-well & _lsq scanner over binary .f64 trace dumps.
/ Run from inside a trace directory containing `meta.f64`, `stats.f64`, `time.f64`, and `gpu.f64`:
/   target_placeholder /path/to/scripts/trace_scan.k
/   (target_placeholder above is where your compiled C Kona binary `k` path will go)
/
/ Input binary files (little-endian float64 arrays):
/   meta.f64  : [n_frames, n_cols, target_col_idx]
/   stats.f64 : n_frames * n_cols trace matrix (rows = steps/frames, cols = metrics/layers)
/   time.f64  : integer column indices to cluster via converge-roll gravity wells
/   gpu.f64   : integer column indices eligible for top-10 _lsq linear predictor of target_col_idx
/ Output:
/   scan.txt  : one line per metric array (mu, dd, nw, ut, cf, tc, up, ce, bj, c, r2, roll_steps, g10)
\p 0
m: "d" 1: `meta.f64
nf: _ m@0
nc: _ m@1
iF: _ m@2
lh: (nf;nc)#"d" 1: `stats.f64
tc: _ "d" 1: `time.f64
gc: _ "d" 1: `gpu.f64
nt: #tc
f1: 1.0*nf-1

/ ---------- per-column mean (mu), draw-up above running min (dd), new highs (nw), up-tick share (ut)
mu: (+/lh)%nf
dd: (+/lh-&\lh)%nf
hi: |\lh
nw: +/ 0.0+ (1_ hi) > -1_ hi
ut: (+/ 0.0+ 1_>':lh)%f1

/ ---------- per-step diff correlation matrix C across all columns
ch: 1_-':lh
cm: (+/ch)%f1
cz: ch -\: cm
sd: _sqrt (+/cz*cz)%f1
zz: cz %\: 1e-12|sd
A: +zz
C: (A _dot/:\: A)%f1
cf: C@iF

/ ---------- converge-roll gravity wells: each column rolls to its heaviest correlated parent (r > 0.3) until fixed point
T: C[tc;tc]
mt: mu@tc
H: mt >/: mt
S: (T*H)-2.0*~H
mx: |/'S
up: S?'mx
ok: mx>0.3
up: (up*ok)+(!nt)*~ok
r: {[a] up@a}\!nt
ce: *|r

/ ---------- step of each column's biggest jump
bj: {[a] a?|/a}'+ch

/ ---------- _lsq linear readout from top-10 heaviest predictor columns (+ constant)
g10: gc@(10&#gc)#>mu@gc
yv: lh[;iF]
Xm: (+lh[;g10]),,nf#1.0
co: yv _lsq Xm
pr: +/co*Xm
r2: 1-(+/(yv-pr)^2)%1e-12|+/(yv-(+/yv)%nf)^2

`scan.txt 0: (5: mu; 5: dd; 5: nw; 5: ut; 5: cf; 5: tc; 5: up; 5: ce; 5: bj; 5: co; 5: r2; 5: #r; 5: g10)
`0: "scan done: ",(5: nf)," frames, ",(5: nc)," stats, roll ",(5: #r)," steps, ",(5: #?ce)," wells, _lsq R2 ",(5: r2),"\n"
\\
