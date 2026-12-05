"""Self-contained interactive network explorer (single HTML file, no external libraries).

Features: data-set and method selector, top-k slider, true-positive / false-positive / missed-edge colouring,
node size = predicted out-degree, drag nodes, pan/zoom, hover tooltips with scores and ranks, gene search,
light/dark theme (follows the OS), a table view of the displayed edges and a PNG-free vector (SVG) rendering.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .naming import pretty

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GRN explorer</title>
<style>
:root{color-scheme:light;--bg:#fcfcfb;--panel:#f4f3f0;--ink:#0b0b0b;--ink2:#52514e;--grid:#e4e3df;--tp:#1baf7a;--fp:#eb6834;--miss:#8a8985;--node:#2a78d6;--tf:#6250d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#1a1a19;--panel:#232321;--ink:#f0efec;--ink2:#c3c2b7;--grid:#383835;--tp:#199e70;--fp:#d95926;--miss:#8a8985;--node:#3987e5;--tf:#9085e9}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#1a1a19;--panel:#232321;--ink:#f0efec;--ink2:#c3c2b7;--grid:#383835;--tp:#199e70;--fp:#d95926;--miss:#8a8985;--node:#3987e5;--tf:#9085e9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--grid);display:flex;flex-wrap:wrap;gap:12px;align-items:center}
h1{font-size:16px;margin:0 12px 0 0}label{color:var(--ink2);font-size:12px;display:flex;flex-direction:column;gap:2px}
select,input[type=text],button{background:var(--panel);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:5px 8px;font:inherit}
main{display:grid;grid-template-columns:1fr 340px;gap:0;min-height:calc(100vh - 62px)}
#view{position:relative;min-height:60vh}svg{width:100%;height:100%;min-height:60vh;display:block;cursor:grab;background:var(--bg)}
aside{border-left:1px solid var(--grid);padding:12px 16px;background:var(--panel);overflow:auto;max-height:calc(100vh - 62px)}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin:6px 0}
.legend i{display:inline-block;width:18px;height:0;border-top:3px solid;vertical-align:middle;margin-right:4px}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:3px 4px;text-align:left;border-bottom:1px solid var(--grid)}
#tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:12px;display:none;max-width:260px;z-index:5}
.stat{font-size:12px;color:var(--ink2)}.stat b{color:var(--ink)}
@media (max-width:820px){main{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid var(--grid);max-height:none}}
text.lbl{fill:var(--ink);font-size:11px;paint-order:stroke;stroke:var(--bg);stroke-width:3px;pointer-events:none}
</style></head><body>
<header><h1>Gene regulatory network explorer</h1>
<label>Data set<select id="ds"></select></label>
<label>Method<select id="method"></select></label>
<label>Compare with<select id="method2"><option value="">(none)</option></select></label>
<label>Top-k edges: <b id="kv"></b><input type="range" id="k" min="1" max="100" value="20"></label>
<label>Find gene<input type="text" id="q" placeholder="e.g. Gata1"></label>
<button id="theme">Theme</button><button id="reset">Re-layout</button></header>
<main><div id="view"><svg id="svg"><defs><marker id="a-tp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" style="fill:var(--tp)"/></marker><marker id="a-fp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" style="fill:var(--fp)"/></marker><marker id="a-miss" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" style="fill:var(--miss)"/></marker></defs><g id="vp"><g id="edges"></g><g id="nodes"></g><g id="labels"></g></g></svg><div id="tip"></div></div>
<aside><div class="stat" id="stats"></div>
<div class="legend"><span><i style="border-color:var(--tp)"></i>true edge predicted</span><span><i style="border-color:var(--fp)"></i>false positive</span><span><i style="border-color:var(--miss);border-top-style:dashed"></i>true edge missed</span></div>
<p class="stat">Node size = predicted out-degree among the shown edges; violet nodes are transcription factors. Edge width = score. Drag nodes, scroll to zoom, drag background to pan.</p>
<table id="tbl"><thead><tr><th>#</th><th>regulator → target</th><th>score</th><th>truth</th></tr></thead><tbody></tbody></table></aside></main>
<script>
const D = __DATA__;
const $=id=>document.getElementById(id), NS="http://www.w3.org/2000/svg";
let cur, sim, tf={x:0,y:0,k:1};
for(const n of Object.keys(D.datasets)){const o=document.createElement("option");o.value=n;o.textContent=n;$("ds").appendChild(o)}
function setupMethods(){const d=D.datasets[$("ds").value];for(const id of ["method","method2"]){const s=$(id),keep=s.value;s.innerHTML=id=="method2"?'<option value="">(none)</option>':"";for(const m of Object.keys(d.methods)){const o=document.createElement("option");o.value=m;o.textContent=D.pretty[m]||m;s.appendChild(o)}if(keep&&d.methods[keep])s.value=keep}
 if(!$("method").value)$("method").value=Object.keys(d.methods)[0];$("k").max=Math.min(100,d.maxk);$("k").value=Math.min(d.ntruth??d.truth.length,$("k").max)}
function edgesOf(d,m,k){return d.methods[m].slice(0,k)}
function build(){const d=D.datasets[$("ds").value],k=+$("k").value;$("kv").textContent=k;
 const m=$("method").value,m2=$("method2").value;const truth=new Set(d.truth.map(e=>e[0]+">"+e[1]));
 const shown=edgesOf(d,m,k).map(e=>({s:e[0],t:e[1],w:e[2],tp:truth.has(e[0]+">"+e[1])}));
 let extra=[];if(m2){extra=edgesOf(d,m2,k).map(e=>({s:e[0],t:e[1],w:e[2],tp:truth.has(e[0]+">"+e[1]),alt:true}))}
 const predSet=new Set(shown.map(e=>e.s+">"+e.t));const missed=d.hideMissed?[]:d.truth.filter(e=>!predSet.has(e[0]+">"+e[1])).map(e=>({s:e[0],t:e[1],w:0,miss:true,sign:e[2]}));
 const names=new Set();[...shown,...extra,...missed].forEach(e=>{names.add(e.s);names.add(e.t)});
 const prev=cur?Object.fromEntries(cur.nodes.map(n=>[n.id,n])):{};const W=$("svg").clientWidth||800,H=$("svg").clientHeight||600;
 const nodes=[...names].map((id,i)=>prev[id]||{id,x:W/2+Math.cos(i*2.4)*W*0.38*(0.4+0.6*Math.random()),y:H/2+Math.sin(i*2.4)*H*0.38*(0.4+0.6*Math.random()),vx:0,vy:0});
 const idx=Object.fromEntries(nodes.map((n,i)=>[n.id,i]));const out={};shown.forEach(e=>out[e.s]=(out[e.s]||0)+1);
 nodes.forEach(n=>{n.out=out[n.id]||0;n.tf=d.tfs.includes(n.id)});
 const links=[...shown,...extra,...missed].map(e=>({...e,a:idx[e.s],b:idx[e.t]}));
 cur={d,nodes,links,shown,m,k};stats(d,shown,missed,m);table(shown,truth);draw();relax(220)}
function stats(d,shown,missed,m){const tp=shown.filter(e=>e.tp).length;const prec=shown.length?tp/shown.length:0;
 $("stats").innerHTML=`<b>${D.pretty[m]||m}</b> on <b>${$("ds").value}</b><br>${d.genes} genes · ${d.ntruth??d.truth.length} true edges${d.hideMissed?" (missed edges not drawn)":""}<br>top-${shown.length}: <b>${tp}</b> true / <b>${shown.length-tp}</b> false · precision <b>${(prec*100).toFixed(0)}%</b> · recall <b>${(tp/(d.ntruth??d.truth.length)*100).toFixed(0)}%</b><br>AUROC <b>${(d.auroc[m]??NaN).toFixed(3)}</b> · AUPR ratio <b>${(d.aupr_ratio[m]??NaN).toFixed(2)}</b>`}
function table(shown,truth){const b=$("tbl").tBodies[0];b.innerHTML="";shown.forEach((e,i)=>{const r=b.insertRow();r.innerHTML=`<td>${i+1}</td><td>${e.s} → ${e.t}</td><td>${e.w.toFixed(3)}</td><td>${e.tp?"✓ true":"✗ false"}</td>`})}
function el(n,a){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e}
function draw(){const g=$("edges"),gn=$("nodes"),gl=$("labels");g.innerHTML=gn.innerHTML=gl.innerHTML="";
 const wmax=Math.max(1e-9,...cur.links.filter(l=>!l.miss).map(l=>l.w));
 cur.links.forEach(l=>{l.el=el("line",{stroke:l.miss?"var(--miss)":l.tp?"var(--tp)":"var(--fp)","stroke-width":l.miss?1.2:1+3*l.w/wmax,"stroke-dasharray":l.miss?"5 4":l.alt?"2 3":"","stroke-opacity":l.miss?0.7:0.85,"marker-end":l.miss?"url(#a-miss)":l.tp?"url(#a-tp)":"url(#a-fp)"});
  l.el.addEventListener("mousemove",ev=>tip(ev,`<b>${l.s} → ${l.t}</b><br>${l.miss?"true edge, not in top-k ("+(l.sign||"")+")":"score "+l.w.toFixed(4)+(l.tp?" · true edge":" · not in reference")}${l.alt?"<br>(comparison method)":""}`));l.el.addEventListener("mouseleave",()=>$("tip").style.display="none");g.appendChild(l.el)});
 cur.nodes.forEach(n=>{n.el=el("circle",{r:6+3*Math.sqrt(n.out),fill:n.tf?"var(--tf)":"var(--node)",stroke:"var(--bg)","stroke-width":2});
  n.el.addEventListener("mousemove",ev=>tip(ev,`<b>${n.id}</b><br>${n.tf?"transcription factor":"gene"} · predicted out-degree ${n.out}`));n.el.addEventListener("mouseleave",()=>$("tip").style.display="none");
  n.el.addEventListener("mousedown",ev=>{ev.stopPropagation();drag=n;n.fixed=true});gn.appendChild(n.el);
  n.lb=el("text",{class:"lbl"});n.lb.textContent=n.id;gl.appendChild(n.lb)});place()}
function place(){const q=$("q").value.trim().toLowerCase();cur.links.forEach(l=>{const A=cur.nodes[l.a],B=cur.nodes[l.b];const dx=B.x-A.x,dy=B.y-A.y,d=Math.hypot(dx,dy)||1,r=6+3*Math.sqrt(B.out)+3;l.el.setAttribute("x1",A.x);l.el.setAttribute("y1",A.y);l.el.setAttribute("x2",B.x-dx/d*r);l.el.setAttribute("y2",B.y-dy/d*r)});
 cur.nodes.forEach(n=>{n.el.setAttribute("cx",n.x);n.el.setAttribute("cy",n.y);n.lb.setAttribute("x",n.x+9);n.lb.setAttribute("y",n.y-9);const hit=q&&n.id.toLowerCase().includes(q);n.el.setAttribute("stroke",hit?"var(--ink)":"var(--bg)");n.el.setAttribute("stroke-width",hit?3.5:2)})}
function tip(ev,h){const t=$("tip");t.innerHTML=h;t.style.display="block";t.style.left=ev.clientX+12+"px";t.style.top=ev.clientY+12+"px"}
function relax(n){cancelAnimationFrame(sim);let i=0;const W=$("svg").clientWidth||800,H=$("svg").clientHeight||600;
 (function step(){const N=cur.nodes;for(let it=0;it<3;it++){for(let a=0;a<N.length;a++)for(let b=a+1;b<N.length;b++){let dx=N[a].x-N[b].x,dy=N[a].y-N[b].y,d2=dx*dx+dy*dy+0.01,f=9000/d2,d=Math.sqrt(d2);N[a].vx+=dx/d*f;N[a].vy+=dy/d*f;N[b].vx-=dx/d*f;N[b].vy-=dy/d*f}
  cur.links.forEach(l=>{const A=N[l.a],B=N[l.b];let dx=B.x-A.x,dy=B.y-A.y,d=Math.sqrt(dx*dx+dy*dy)+0.01,f=(d-150)*0.015*(l.miss?0.3:1);A.vx+=dx/d*f;A.vy+=dy/d*f;B.vx-=dx/d*f;B.vy-=dy/d*f});
  N.forEach(n=>{n.vx+=(W/2-n.x)*0.0025;n.vy+=(H/2-n.y)*0.0025;if(!n.fixed||n===drag){n.x+=n.vx*0.5;n.y+=n.vy*0.5}n.vx*=0.6;n.vy*=0.6})}
  place();if(i++<n||drag)sim=requestAnimationFrame(step)})()}
let drag=null,pan=null;const svg=$("svg");
function pt(ev){const r=svg.getBoundingClientRect();return[(ev.clientX-r.left-tf.x)/tf.k,(ev.clientY-r.top-tf.y)/tf.k]}
svg.addEventListener("mousedown",ev=>{pan=[ev.clientX-tf.x,ev.clientY-tf.y]});
window.addEventListener("mousemove",ev=>{if(drag){[drag.x,drag.y]=pt(ev);place()}else if(pan){tf.x=ev.clientX-pan[0];tf.y=ev.clientY-pan[1];vp()}});
window.addEventListener("mouseup",()=>{if(drag){drag.fixed=false;drag=null}pan=null});
svg.addEventListener("wheel",ev=>{ev.preventDefault();const r=svg.getBoundingClientRect(),mx=ev.clientX-r.left,my=ev.clientY-r.top,f=ev.deltaY<0?1.12:0.89;tf.x=mx-(mx-tf.x)*f;tf.y=my-(my-tf.y)*f;tf.k*=f;vp()},{passive:false});
function vp(){$("vp").setAttribute("transform",`translate(${tf.x},${tf.y}) scale(${tf.k})`)}
$("ds").onchange=()=>{setupMethods();cur=null;build()};["method","method2","k"].forEach(i=>$(i).oninput=build);$("q").oninput=()=>place();
$("reset").onclick=()=>{cur=null;tf={x:0,y:0,k:1};vp();build()};
$("theme").onclick=()=>{const r=document.documentElement;const dark=(r.dataset.theme?r.dataset.theme=="dark":matchMedia("(prefers-color-scheme:dark)").matches);r.dataset.theme=dark?"light":"dark"};
setupMethods();build();
</script></body></html>"""


def build_explorer(entries: list[dict], path: str):
    """entries: dicts with keys name, genes, tfs, truth (list of [reg, tgt, sign]), methods {name: S}, auroc{}, aupr_ratio{}, mask.

    Only the top-100 edges per method are embedded.  Optional keys for large reference networks (real data):
    ``ntruth`` (number of true edges, when ``truth`` lists only the ones needed to colour the predictions) and
    ``hide_missed`` (do not draw the true edges missing from the top-k)."""
    data = {"datasets": {}, "pretty": {}}
    for e in entries:
        mask = e["mask"]
        methods, maxk = {}, 0
        for m, S in e["scores"].items():
            s = np.where(mask, S, -np.inf)
            order = np.argsort(-s, axis=None, kind="stable")[: min(100, int(mask.sum()))]
            ti, gj = np.unravel_index(order, s.shape)
            top = s[ti, gj]
            norm = (top - top.min()) / (top.max() - top.min() + 1e-12)
            methods[m] = [[e["tfs"][i], e["genes"][j], round(float(w), 4)] for i, j, w in zip(ti, gj, 0.05 + 0.95 * norm)]
            maxk = max(maxk, len(methods[m]))
            data["pretty"][m] = pretty(m)
        data["datasets"][e["name"]] = dict(genes=len(e["genes"]), tfs=e["tfs"], truth=e["truth"], methods=methods, maxk=maxk,
                                           auroc={k: round(float(v), 4) for k, v in e["auroc"].items()},
                                           aupr_ratio={k: round(float(v), 4) for k, v in e["aupr_ratio"].items()})
        if "ntruth" in e:
            data["datasets"][e["name"]]["ntruth"] = int(e["ntruth"])
        if e.get("hide_missed"):
            data["datasets"][e["name"]]["hideMissed"] = True
    html = HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path
