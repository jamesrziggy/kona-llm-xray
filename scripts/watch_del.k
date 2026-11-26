/ watch_del.k - Live training watcher in real C Kona supporting sparse/pruned weight tables.
/ Usage:
/   target_placeholder -i 18444 scripts/watch_del.k
/   (target_placeholder above is where your compiled C Kona binary `k` path will go)
/
/ Watches over localhost IPC:
/   - every step  : live weights (surviving sparse weights indexed by `ri`), grads, travel, batch token losses
/   - every check : per-spot probe losses (running low, falling-now, stalled count, forgetting = la-lo)
/   - softmax     : per-vocab error push-down (`down`), pull-up (`up`), top-1 guess (`top`), wrong top-1 (`wtop`)
/   - attention   : per-head sink mass, prev-token mass, mean lookback distance, copy/induction mass, entropy
/   - board       : plain numeric columns (no string building inside Kona; avoids small-pool memory leaks)
/
/ Strict C Kona rules: <=7-char symbols, 4: door checks, no functions in lists, inline chk update, no nested <.
st: 0
ck: 0

/ ---------- door validation (4: types: 1 int, 2 float, -1 ints, -2 floats)
ty: {[d;f;t] lz: 0; t=4: d[f]}
ln: {[d;f;n] lz: 0; n=#d[f]}
din: {[d] lz: 0; :[~ty[d;`starts;-1]; "starts is not ints"; ~ty[d;`w;-2]; "w is not floats"; ~ty[d;`tg;-1]; "tg is not ints"; ~ty[d;`qt;-1]; "qt is not ints"; ~ty[d;`nv;1]; "nv is not an int"; ~ty[d;`nh;1]; "nh is not an int"; ~ty[d;`ri;-1]; "ri is not ints"; ""]}
dst: {[d] lz: 0; :[~ty[d;`step;1]; "step is not an int"; ~ty[d;`w;-2]; "w is not floats"; ~ty[d;`g;-2]; "g is not floats"; ~ln[d;`w;#W0]; "w is wrong length"; ~ln[d;`g;#W0]; "g is wrong length"; ~ty[d;`bt;-1]; "bt is not ints"; ~ty[d;`bl;-2]; "bl is not floats"; ~ln[d;`bl;#d[`bt]]; "bl and bt differ in length"; ""]}
dck: {[d] lz: 0; :[~ty[d;`loss;-2]; "loss is not floats"; ~ln[d;`loss;#tg]; "loss is wrong length"; ""]}
dsf: {[d] lz: 0; :[~ty[d;`logit;-2]; "logit is not floats"; ~ty[d;`right;-1]; "right is not ints"; ~ln[d;`logit;nv*#d[`right]]; "logit and right do not fit"; ""]}
dhd: {[d] lz: 0; :[~ty[d;`hi;1]; "hi is not an int"; ~ty[d;`a;-2]; "a is not floats"; ~ln[d;`a;nr*tt]; "a is wrong length"; ""]}

/ ---------- init: tensor starts, baseline W0, vocab/head sizes, probe targets, induction patterns
zv: {[e] lz: 0; bls:: nv#0.0; blc:: nv#0.0; hps:: nv#0.0; hss:: nv#0.0; tps:: nv#0.0; tss:: nv#0.0; 0}
zt: {[e] lz: 0; sdd:: (#b)#0.0; scg:: (#b)#0.0; scd:: (#b)#0.0; sn:: 0; 0}
cp: {[s] lz: 0; e: s=/:s; {[a] 0.0+0,-1_ a}'e}
ain: {[e] lz: 0; ps:: (nq*tt)#!tt; D:: (nq*tt)#{[a] 0.0+a-!tt}'!tt; pp:: 0.0+ps>0; pj:: 0|ps-1; M:: ,/cp'(nq,tt)#qt; hm: |/'M*~0>D; ha:: 0.0+hm; nr:: nq*tt; i0:: tt*!nr; ip:: i0+pj; Df:: ,/D; MH:: ,/M*ha; 0}
ini: {[d] lz: 0; b:: d[`starts]; W0:: d[`w]; Wp:: W0; tr:: (#W0)#0.0; nv:: d[`nv]; dm:: d[`dm]; tg:: d[`tg]; qt:: d[`qt]; nq:: d[`nq]; tt:: d[`tt]; ri:: d[`ri]; tl:: #ri; g:: =tg; gc:: #:'g; u:: tg@*:'g; kw:: &gc>4; wb:: nv#99.0; ws:: nv#0; wf:: nv#0.0; wa:: nv#0.0; vm:: nv#0; zv 0; zt 0; sz 0; nh:: d[`nh]; hz:: (5*nh)#0.0; ain 0; .((`tens;#b);(`spots;#tg);(`words;#kw);(`copy;+/ha))}

/ ---------- every step: sparse row pushes + tensor travel / grad cosine / step alignment
rw: {[v] lz: 0; s: @[nv#0.0;ri;+;v*v]; _sqrt 1e-300|s}
rows: {[W;G] lz: 0; Gh: (-tl)#G; Wh: (-tl)#W; Gt: tl#G; Wt: tl#W; hps:: hps+_sqrt @[nv#0.0;ri;+;Gh*Gh]; hd: @[nv#0.0;ri;+;Gh*Wh]; hss:: hss+hd%rw Wh; tps:: tps+_sqrt @[nv#0.0;ri;+;Gt*Gt]; td: @[nv#0.0;ri;+;Gt*Wt]; tss:: tss+td%rw Wt; 0}
stp: {[s;W;G;bl;bt] lz: 0; if[st=0; Gp:: G; gq:: +/'b _ G*G]; df: W-Wp; tr:: tr+_abs df; gg: +/'b _ G*G; dd: +/'b _ df*df; gp: +/'b _ G*Gp; dn: +/'b _ df*-G; cg: gp%_sqrt 1e-300|gg*gq; cd: dn%_sqrt 1e-300|dd*gg; ww:: +/'b _ W*W; sdd:: sdd+dd; scg:: scg+cg; scd:: scd+cd; sn:: sn+1; rows[W;G]; bls:: @[bls;bt;+;bl]; blc:: @[blc;bt;+;1.0]; Wp:: W; Gp:: G; gq:: gg; st:: st+1; .((`step;s);(`travel;+/tr);(`bls;+/bls);(`gg;gg);(`dd;dd);(`cg;cg);(`cd;cd))}

/ ---------- probe check (inline update avoids C Kona ~4 MB/check retention)
pin: {[c] lz: 0; lo:: c; la:: c; nl:: (#c)#0; nw:: (#c)#0; fn:: (#c)#0.0; 0}
vup: {[e] lz: 0; m: blc>19; a: (bls%1.0|blc)+99*~m; nb: wb>a; wf:: (m*0|wb-a)*90>wb; ws:: (ws+m)*~nb; wb:: wb&a; wa:: a; vm:: m; 0}
chk: {[c] lz: 0; if[ck=0; pin c]; if[ck>0; fn:: 0|lo-c; nw:: lo>c; lo:: lo&c; nl:: (nl+1)*~nw; la:: c]; ck:: ck+1; vup 0; .((`check;ck-1);(`lows;+/lo);(`wa;wa);(`hps;hps);(`hss;hss);(`tps;tps);(`tss;tss))}

/ ---------- softmax slices: per-word wrong probability soaked up vs missing right probability
sz: {[e] lz: 0; sdn:: nv#0.0; sup:: nv#0.0; stc:: nv#0.0; swt:: nv#0.0; sms:: 0.0; 0}
sfm: {[s;f;L;tq] lz: 0; if[f=1; sz 0]; r: ((#tq),nv)#L; m: |/'r; t1: r?'m; e: _exp r-m; es: +/'e; p: e%es; pt: p@'tq; ms: +/p; yp: @[nv#0.0;tq;+;pt]; yc: @[nv#0.0;tq;+;1.0]; sdn:: sdn+ms-yp; sup:: sup+yc-yp; stc:: @[stc;t1;+;1.0]; swt:: @[swt;t1;+;0.0+~t1=tq]; sms:: sms+(+/ms); .((`step;s);(`mass;sms))}
sdo: {[s] lz: 0; .((`step;s);(`down;sdn);(`up;sup);(`top;stc);(`wtop;swt))}

/ ---------- attention per head: sink, prev, distance, copy/induction, entropy
hst: {[a] lz: 0; sk: (+/a@i0)%nr; pv: (+/pp*a@ip)%+/pp; ds: (+/a*Df)%nr; ci: (+/a*MH)%1.0|+/ha; lg: _log a+1e-30; en: -(+/a*lg)%nr; sk,pv,ds,ci,en}
hed: {[i;a] lz: 0; v: hst a; hz:: @[hz;(5*i)+!5;:;v]; .((`hi;i);(`stats;v))}

/ ---------- board columns
pw: {[v] lz: 0; (+/'v@g)%gc}
top: {[v;c;n] lz: 0; c@(n&#c)#>v@c}
bot: {[v;c;n] lz: 0; c@(n&#c)#>-v@c}
ef: {[e] lz: 0; tv: +/'b _ tr; (+/'b _ _abs Wp-W0)%1e-300|tv}
bpr: {[e] lz: 0; f: pw fn; l: pw 1.0*nl; o: pw la-lo; pf: top[f;kw;6]; ps: top[l;kw;6]; po: top[o;kw;6]; .((`mloss;(+/la)%#la);(`nbest;+/nw);(`stall;+/nl>4);(`pfi;u@pf);(`pfv;f@pf);(`psi;u@ps);(`psv;l@ps);(`poi;u@po);(`pov;o@po))}
bvo: {[e] lz: 0; c: &vm; vf: top[wf;c;6]; vs: top[1.0*ws;c;6]; .((`vseen;+/vm);(`vfi;vf);(`vfv;wf@vf);(`vsi;vs);(`vsv;1.0*ws@vs))}
bsm: {[e] lz: 0; a: !nv; sd: top[sdn;a;6]; su: top[sup;a;6]; sw: top[swt;a;6]; .((`sdi;sd);(`sdv;sdn@sd);(`sui;su);(`suv;sup@su);(`swi;sw);(`swv;swt@sw))}
bwt: {[e] lz: 0; t: !#b; rs: 1000*(_sqrt sdd%sn)%_sqrt 1e-300|ww; fp: scg%sn; we: ef 0; wm: top[rs;t;4]; wq: bot[fp;t;4]; wd: bot[we;t;4]; .((`wmi;wm);(`wmv;rs@wm);(`wfi;wq);(`wfv;fp@wq);(`wwi;wd);(`wwv;we@wd))}
bw0: {[e] lz: 0; .((`wmi;!0);(`wmv;0#0.0);(`wfi;!0);(`wfv;0#0.0);(`wwi;!0);(`wwv;0#0.0))}
brd: {[s] lz: 0; p: bpr 0; v: bvo 0; m: bsm 0; w: :[sn=0; bw0 0; bwt 0]; r: .((`step;s);(`check;ck-1);(`probe;p);(`vocab;v);(`soft;m);(`wts;w);(`heads;hz)); zv 0; zt 0; r}

/ ---------- outer IPC door (.m.g) and silent one-way handler (.m.s)
ok: {[d] lz: 0; :[~5=4:d; "not a dictionary"; ~4=4:d[`do]; "do is not a symbol"; dr d]}
dr: {[d] lz: 0; w: d[`do]; :[w~`step; dst d; w~`check; dck d; w~`soft; dsf d; w~`head; dhd d; w~`init; din d; ""]}
run: {[d] lz: 0; w: d[`do]; :[w~`step; stp[d[`step];d[`w];d[`g];d[`bl];d[`bt]]; w~`check; chk d[`loss]; w~`soft; sfm[d[`step];d[`first];d[`logit];d[`right]]; w~`sdone; sdo d[`step]; w~`head; hed[d[`hi];d[`a]]; w~`board; brd d[`step]; w~`init; ini d; .,(`bad;"unknown message")]}
.m.g: {[d] lz: 0; e: ok d; :[(#e)>0; .,(`bad;e); run d]}
.m.s: {[d] lz: 0; 0}
