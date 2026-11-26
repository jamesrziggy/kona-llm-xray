/ kv_scan.k - Real C Kona live KV-cache scanner (IPC server)
/ Usage:
/   target_placeholder -i 18488 scripts/kv_scan.k
/   (target_placeholder above is where your compiled C Kona binary `k` path will go)
/
/ Strict C Kona rules enforced:
/   - Every symbol name <= 7 chars (src/0.c writes >7-char symbols unpadded over IPC).
/   - Every function starts with `lz: 0;`; no x/y/z local variable names; explicit lambda params.
/   - No nested `<` (use `>`); no functions in lists; numeric arrays only over IPC.
/   - Every IPC message validated at the door with `4:` and refused via `.,(`bad;"reason")`.
/   - One-way messages (.m.s) ignored so arbitrary text cannot execute as commands.

ty: {[d;f;t] lz: 0; t=4: d[f]}
dsc: {[d] lz: 0; :[~ty[d;`nf;1]; "nf not int"; ~ty[d;`nc;1]; "nc not int"; ~ty[d;`mat;-2]; "mat not floats"; ~(d[`nf]*d[`nc])=#d[`mat]; "mat wrong len"; ~ty[d;`thr;2]; "thr not float"; ""]}
dcs: {[d] lz: 0; :[~ty[d;`n;1]; "n not int"; ~ty[d;`m;1]; "m not int"; ~ty[d;`p;-2]; "p not floats"; ~(d[`n]*d[`m])=#d[`p]; "p wrong len"; ~ty[d;`keep;2]; "keep not float"; ""]}
dls: {[d] lz: 0; :[~ty[d;`nf;1]; "nf not int"; ~ty[d;`nc;1]; "nc not int"; ~ty[d;`X;-2]; "X not floats"; ~(d[`nf]*d[`nc])=#d[`X]; "X wrong len"; ~ty[d;`y;-2]; "y not floats"; ~d[`nf]=#d[`y]; "y wrong len"; ""]}
dsm: {[d] lz: 0; :[~ty[d;`nr;1]; "nr not int"; ~ty[d;`nc;1]; "nc not int"; ~ty[d;`mat;-2]; "mat not floats"; ~(d[`nr]*d[`nc])=#d[`mat]; "mat wrong len"; ""]}

/ ---------- scan: per-column mu, draw-up dd, up-tick ut, diff-corr C, converge-roll gravity wells ce, biggest jump bj
scn: {[d] lz: 0; nf: d[`nf]; nc: d[`nc]; thr: d[`thr]; lh: (nf;nc)#d[`mat]; f1: 1.0*nf-1; mu: (+/lh)%nf; dd: (+/lh-&\lh)%nf; ut: (+/0.0+1_>':lh)%f1; ch: 1_-':lh; cm: (+/ch)%f1; cz: ch-\:cm; sd: _sqrt (+/cz*cz)%f1; zz: cz%\:1e-12|sd; A: +zz; C: (A _dot/:\: A)%f1; H: mu>/:mu; S: (C*H)-2.0*~H; mx: |/'S; up: S?'mx; ok: mx>thr; up: (up*ok)+(!nc)*~ok; r: {[a] up@a}\!nc; ce: *|r; bj: {[a] a?|/a}'+ch; .((`mu;mu);(`dd;dd);(`ut;ut);(`C;,/C);(`up;up);(`ce;ce);(`rsteps;#r);(`wells;#?ce);(`bj;bj))}

/ ---------- cas: 5-pass cascading consensus/core & outlier finder
col: {[j] lz: 0; P@(j*N)+!N}
unt: {[e] lz: 0; Cm: col'!M; nrm: _sqrt +/Cm*Cm; U:: Cm%\:1e-300|nrm; q: (+/'U)%N; q%_sqrt 1e-300|+/q*q}
pas: {[I;q;k] lz: 0; s: +/q*U@\:I; (I@k#>s; s)}
qnx: {[K] lz: 0; q: (+/'U@\:K)%#K; q%_sqrt 1e-300|+/q*q}
cas: {[d] lz: 0; N:: d[`n]; M:: d[`m]; P:: d[`p]; q: unt 0; ks: 1|_(d[`keep]*N)*0.2^!5; I: !N; i: 0; K1: !0; S1: !0; do[5; r: pas[I;q;ks@i]; I: r@0; if[i=0; K1: I; S1: r@1]; q: qnx I; i+: 1]; P:: 0#0.0; .((`sizes;ks);(`keep1;K1);(`s1;S1);(`core;I))}

/ ---------- lsq: ordinary least squares readout y ~ X*c + b with exact R^2
lsq: {[d] lz: 0; nf: d[`nf]; nc: d[`nc]; Xm: (+(nf;nc)#d[`X]),,nf#1.0; yv: d[`y]; co: yv _lsq Xm; pr: +/co*Xm; ym: (+/yv)%nf; sst: +/(yv-ym)^2; sse: +/(yv-pr)^2; r2: 1.0-(sse%1e-12|sst); .((`coef;co);(`pred;pr);(`r2;r2))}

/ ---------- sim: row-wise cosine similarity matrix across nr fingerprints of length nc
sim: {[d] lz: 0; nr: d[`nr]; nc: d[`nc]; Rm: (nr;nc)#d[`mat]; rn: _sqrt +/'Rm*Rm; Un: Rm%'1e-12|rn; Sm: Un _dot/:\: Un; .((`nr;nr);(`sim;,/Sm))}

/ ---------- outer IPC door (.m.g) and silent one-way handler (.m.s)
ok: {[d] lz: 0; :[~5=4:d; "not dict"; ~4=4:d[`do]; "do not sym"; dr d]}
dr: {[d] lz: 0; w: d[`do]; :[w~`scan; dsc d; w~`cas; dcs d; w~`lsq; dls d; w~`sim; dsm d; ""]}
run: {[d] lz: 0; w: d[`do]; :[w~`scan; scn d; w~`cas; cas d; w~`lsq; lsq d; w~`sim; sim d; .,(`bad;"unknown do")]}
.m.g: {[d] lz: 0; e: ok d; :[(#e)>0; .,(`bad;e); run d]}
.m.s: {[d] lz: 0; 0}
