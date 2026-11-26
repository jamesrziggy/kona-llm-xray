/ mask.k - Standalone 5-pass cascading masker over weights or channels in real C Kona.
/ Usage:
/   target_placeholder -i 18443 scripts/mask.k
/   (target_placeholder above is where your compiled C Kona binary `k` path will go)
/
/ Message (`do` = `cas`):
/   n    : int64, number of candidate items (weights, channels, or tokens)
/   m    : int64, number of profile columns per item
/   p    : float64 vector of length n*m, flattened column-major (col 0 for all n items, then col 1 ...)
/   keep : float64, pass-1 survivor share (e.g. 0.70 drops bottom 30%)
/ Returns:
/   sizes (kept count per pass), keep1 (pass-1 survivor indices, best first),
/   s1 (pass-1 cosine scores for all n items), core (pass-5 core indices)
/
/ Strict C Kona rules: lz: 0; in every function, <=7-char symbols, 4: door checks, no x/y/z locals, no nested <.
ty: {[d;f;t] lz: 0; t=4: d[f]}
din: {[d] lz: 0; :[~ty[d;`n;1]; "n is not an int"; ~ty[d;`m;1]; "m is not an int"; ~ty[d;`p;-2]; "p is not floats"; ~(d[`n]*d[`m])=#d[`p]; "p is not n*m long"; ~ty[d;`keep;2]; "keep is not a float"; ""]}
col: {[j] lz: 0; P@(j*N)+!N}
unt: {[e] lz: 0; C: col'!M; nr: _sqrt +/C*C; U:: C %\: 1e-300|nr; q: (+/'U)%N; q%_sqrt 1e-300|+/q*q}
pas: {[I;q;k] lz: 0; s: +/q*U@\:I; (I@k#>s; s)}
qnx: {[K] lz: 0; q: (+/'U@\:K)%#K; q%_sqrt 1e-300|+/q*q}
cas: {[d] lz: 0; N:: d[`n]; M:: d[`m]; P:: d[`p]; q: unt 0; ks: 1|_ (d[`keep]*N)*0.2^!5; I: !N; i: 0; K1: !0; S1: !0; do[5; r: pas[I;q;ks@i]; I: r@0; if[i=0; K1: I; S1: r@1]; q: qnx I; i+: 1]; P:: 0#0.0; .((`sizes;ks);(`keep1;K1);(`s1;S1);(`core;I))}
ok: {[d] lz: 0; :[~5=4:d; "not a dictionary"; ~4=4:d[`do]; "do is not a symbol"; ~d[`do]~`cas; "unknown message"; din d]}
.m.g: {[d] lz: 0; e: ok d; :[(#e)>0; .,(`bad;e); cas d]}
.m.s: {[d] lz: 0; 0}
