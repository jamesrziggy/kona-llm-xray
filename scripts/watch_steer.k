/ watch_steer.k - Real C Kona live training watcher, 5-pass cascading masker, and closed-loop controller.
/ Usage:
/   target_placeholder -i 18442 scripts/watch_steer.k
/   (target_placeholder above is where your compiled C Kona binary `k` path will go)
/
/ Strict C Kona rules enforced:
/   - Every symbol name <= 7 chars (src/0.c writes >7-char symbols unpadded).
/   - Every function starts with `lz: 0;`; no x/y/z locals; no nested `<` (use `>`); no functions in lists.
/   - Every IPC message checked at the door with `4:` and refused cleanly via `.,(`bad;"reason")`.
/   - Probe updates kept inline in `chk` (avoids ~4 MB/check retention); no string building in loops.
st: 0
ck: 0

/ ---------- door validation helpers (4: types: 1 int, 2 float, -1 ints, -2 floats)
ty: {[d;f;t] lz: 0; t=4: d[f]}
ln: {[d;f;n] lz: 0; n=#d[f]}
din: {[d] lz: 0; :[~ty[d;`starts;-1]; "starts is not ints"; ~ty[d;`w;-2]; "w is not floats"; ~ty[d;`tg;-1]; "tg is not ints"; ~ty[d;`nc;1]; "nc is not an int"; ~ty[d;`nr;1]; "nr is not an int"; ""]}
dst: {[d] lz: 0; :[~ty[d;`step;1]; "step is not an int"; ~ty[d;`w;-2]; "w is not floats"; ~ty[d;`g;-2]; "g is not floats"; ~ln[d;`w;#W0]; "w is wrong length"; ~ln[d;`g;#W0]; "g is wrong length"; ""]}
dck: {[d] lz: 0; :[~ty[d;`loss;-2]; "loss is not floats"; ~ln[d;`loss;#tg]; "loss is wrong length"; ~ty[d;`rt;-2]; "rt is not floats"; ~ln[d;`rt;nr]; "rt is wrong length"; ""]}
dbr: {[d] lz: 0; :[~ty[d;`step;1]; "step is not an int"; ~ty[d;`vr;2]; "vr is not a float"; ""]}
dcs: {[d] lz: 0; :[~ty[d;`n;1]; "n is not an int"; ~ty[d;`m;1]; "m is not an int"; ~ty[d;`p;-2]; "p is not floats"; ~(d[`n]*d[`m])=#d[`p]; "p is not n*m long"; ~ty[d;`keep;2]; "keep is not a float"; ""]}

/ ---------- 5-pass cascading masker (cas)
col: {[j] lz: 0; P@(j*N)+!N}
unt: {[e] lz: 0; C: col'!M; nrm: _sqrt +/C*C; U:: C %\: 1e-300|nrm; q: (+/'U)%N; q%_sqrt 1e-300|+/q*q}
pas: {[I;q;k] lz: 0; s: +/q*U@\:I; (I@k#>s; s)}
qnx: {[K] lz: 0; q: (+/'U@\:K)%#K; q%_sqrt 1e-300|+/q*q}
cas: {[d] lz: 0; N:: d[`n]; M:: d[`m]; P:: d[`p]; q: unt 0; ks: 1|_ (d[`keep]*N)*0.2^!5; I: !N; i: 0; K1: !0; S1: !0; do[5; r: pas[I;q;ks@i]; I: r@0; if[i=0; K1: I; S1: r@1]; q: qnx I; i+: 1]; P:: 0#0.0; .((`sizes;ks);(`keep1;K1);(`s1;S1);(`core;I))}

/ ---------- init: tensor group starts, initial weights W0, probe category map tg
zt: {[e] lz: 0; sdd:: (#b)#0.0; scg:: (#b)#0.0; scd:: (#b)#0.0; sn:: 0; 0}
cix: {[ci] lz: 0; &tg=ci}
ini: {[d] lz: 0; b:: d[`starts]; W0:: d[`w]; Wp:: W0; tr:: (#W0)#0.0; ww:: +/'b _ W0*W0; gm:: (#b)#1.0; tg:: d[`tg]; nc:: d[`nc]; nr:: d[`nr]; cgp:: cix'!nc; cgc:: 1.0|#:'cgp; rth:: nr#0.0; st:: 0; ck:: 0; zt 0; .((`tens;#b);(`spots;#tg);(`cats;nc))}

/ ---------- step: live weight travel, grad energy, grad cosine, alignment + closed-loop per-group gmul
ef: {[e] lz: 0; tv: +/'b _ tr; (+/'b _ _abs Wp-W0)%1e-300|tv}
sgm: {[cg;we] lz: 0; fl: (-0.10)>cg; lo: (st>7)&(0.42>we); go: (cg>0.25)&(we>0.55); t: 0.35|1.30&((1.0+(0.20*go))-(0.45*fl))-(0.25*lo); gm:: 0.35|1.30&(0.70*gm)+(0.30*t); gm}
stp: {[s;W;G] lz: 0; if[st=0; Gp:: G; gq:: +/'b _ G*G]; df: W-Wp; tr:: tr+_abs df; gg: +/'b _ G*G; dd: +/'b _ df*df; gp: +/'b _ G*Gp; dn: +/'b _ df*-G; cg: gp%_sqrt 1e-300|gg*gq; cd: dn%_sqrt 1e-300|dd*gg; ww:: +/'b _ W*W; sdd:: sdd+dd; scg:: scg+cg; scd:: scd+cd; sn:: sn+1; Wp:: W; Gp:: G; gq:: gg; st:: st+1; g1: sgm[cg;ef 0]; .((`step;s);(`travel;+/tr);(`gg;gg);(`dd;dd);(`cg;cg);(`cd;cd);(`gmul;g1))}

/ ---------- check: inline probe update (falling-now, running low, stalled count, forgetting = la-lo) + routing stats
pin: {[c] lz: 0; lo:: c; la:: c; nl:: (#c)#0; nw:: (#c)#0; fn:: (#c)#0.0; 0}
chk: {[c;r] lz: 0; if[ck=0; pin c]; if[ck>0; fn:: 0|lo-c; nw:: lo>c; lo:: lo&c; nl:: (nl+1)*~nw; la:: c]; rth:: r; ck:: ck+1; .((`ck;ck-1);(`lows;+/lo);(`mloss;(+/la)%#la);(`nbest;+/nw);(`stall;+/nl>2))}

/ ---------- board + closed-loop macro controller (ctl): probe health + tensor motion + steering levers
pc: {[v] lz: 0; (+/'v@cgp)%cgc}
top: {[v;c;n] lz: 0; c@(n&#c)#>v@c}
bot: {[v;c;n] lz: 0; c@(n&#c)#>-v@c}
bpr: {[e] lz: 0; .((`mloss;(+/la)%#la);(`nbest;+/nw);(`stall;+/nl>2);(`catlo;pc lo);(`catla;pc la);(`catfn;pc fn);(`catfg;pc la-lo);(`catst;pc 1.0*nl>2))}
bwt: {[e] lz: 0; t: !#b; rs: 1000*(_sqrt sdd%sn)%_sqrt 1e-300|ww; fp: scg%sn; al: scd%sn; we: ef 0; wm: top[rs;t;6]; wq: bot[fp;t;6]; wd: bot[we;t;6]; .((`wmi;wm);(`wmv;rs@wm);(`wfi;wq);(`wfv;fp@wq);(`wwi;wd);(`wwv;we@wd);(`rs;rs);(`fp;fp);(`al;al);(`we;we))}
bw0: {[e] lz: 0; z0: (#b)#0.0; we: :[st>0; ef 0; z0]; .((`wmi;!0);(`wmv;0#0.0);(`wfi;!0);(`wfv;0#0.0);(`wwi;!0);(`wwv;0#0.0);(`rs;z0);(`fp;z0);(`al;z0);(`we;we))}
ctl: {[pr;wt;vr] lz: 0; fg: pr[`catfg]; me: (+/wt[`we])%#wt[`we]; sf: (1.0*pr[`stall])%#tg; bf: (1.0*pr[`nbest])%#tg; lrm: :[(st>10)&((0.42>me)|(sf>0.40)); 0.72; (st>10)&((me>0.70)&(bf>0.15)); 1.08; 1.00]; klm: 0.80|3.00&((1.0+(18.0*(0.0|(fg@4)-0.02)))+(2.5*(0.0|(rth@18)-0.20))); rtm: 0.80|2.50&((1.0+(3.0*(0.0|(rth@2)-0.30)))+(2.0*(0.0|(fg@0)-0.05))); bsm: 1.00|3.00&((1.0+(4.0*(0.0|(rth@9)-1.02)))+(8.0*(0.0|(fg@2)-0.05))); usm: 1.00|2.50&((1.0+(4.0*(0.0|0.25-(rth@15))))+(6.0*(0.0|(fg@3)-0.05))); scm: :[(vr>0.01)&(0.70>vr); 1.80; vr>1.35; 0.60; 1.00]; injt: 1*(((rth@2)>0.32)|((fg@0)>0.06)); injp: 1*(((fg@4)>0.05)|((rth@18)>0.22)); injb: 1*(((rth@9)>1.05)|((fg@2)>0.06)); .((`lrm;lrm);(`klm;klm);(`rtm;rtm);(`bsm;bsm);(`usm;usm);(`scm;scm);(`injt;injt);(`injp;injp);(`injb;injb))}
brd: {[s;vr] lz: 0; pr: bpr 0; wt: :[sn=0; bw0 0; bwt 0]; ct: ctl[pr;wt;vr]; r: .((`step;s);(`ck;ck-1);(`probe;pr);(`wts;wt);(`rts;rth);(`travel;+/tr);(`ctl;ct);(`gmul;gm)); zt 0; r}

/ ---------- outer IPC door (.m.g) and silent one-way handler (.m.s)
ok: {[d] lz: 0; :[~5=4:d; "not a dictionary"; ~4=4:d[`do]; "do is not a symbol"; dr d]}
dr: {[d] lz: 0; w: d[`do]; :[w~`step; dst d; w~`check; dck d; w~`board; dbr d; w~`init; din d; w~`cas; dcs d; ""]}
run: {[d] lz: 0; w: d[`do]; :[w~`step; stp[d[`step];d[`w];d[`g]]; w~`check; chk[d[`loss];d[`rt]]; w~`board; brd[d[`step];d[`vr]]; w~`init; ini d; w~`cas; cas d; .,(`bad;"unknown message")]}
.m.g: {[d] lz: 0; e: ok d; :[(#e)>0; .,(`bad;e); run d]}
.m.s: {[d] lz: 0; 0}
