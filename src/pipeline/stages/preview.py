"""Specialist preview stage helpers."""

from __future__ import annotations

import json
from pathlib import Path

from src.formatting.chart_serializer import midi_to_note_name


def _write_studio_html(
    notes: list[dict],
    beats: list[dict],
    title: str,
    artist: str,
    duration: float,
    stem_files: list[tuple[str, str]],
    out_html: Path,
) -> None:
    payload = {
        "title": title,
        "artist": artist,
        "duration": round(duration, 2),
        "notes": [
            {
                "t": round(float(n["t"]), 4),
                "d": round(float(n["d"]), 4),
                "s": int(n["string"]),
                "f": int(n["fret"]),
                "midi": int(n["midi"]),
                "noteName": midi_to_note_name(int(n["midi"])),
                "techs": list(n.get("techniques", [])),
            }
            for n in notes
        ],
        "beats": beats,
    }
    import html as html_mod

    esc_artist = html_mod.escape(str(artist), quote=True)
    esc_title = html_mod.escape(str(title), quote=True)
    opts = "\n".join(
        f'<option value="{html_mod.escape(str(fname), quote=True)}"'
        f'{" selected" if i == 0 else ""}>{html_mod.escape(str(label))}</option>'
        for i, (fname, label) in enumerate(stem_files)
    )
    default_src = (
        html_mod.escape(str(stem_files[0][0]), quote=True) if stem_files else ""
    )
    payload_json = json.dumps(payload).replace("</", "<\\/")
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>{esc_artist} — {esc_title} (Lead Chart Studio)</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3}}
header,.controls{{padding:12px 18px;background:#161b22;border-bottom:1px solid #30363d;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}}
select,button{{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 10px;cursor:pointer}}
button.active{{background:#1f6feb;border-color:#388bfd;color:#fff;font-weight:600}}
canvas{{width:100%;height:300px;display:block;background:#090d12;border-radius:8px;cursor:crosshair}}
.wrap{{padding:16px 18px}}
</style></head><body>
<header><div><h2 style="margin:0;font-size:17px">{esc_artist} — {esc_title}</h2>
<div style="font-size:12px;color:#8b949e">{len(notes)} Lead/Solo Notes · Fret + Note Learning Mode</div></div>
<div id="nowNote" style="font-family:ui-monospace,monospace;color:#f2cc60;font-weight:700">Playing: —</div></header>
<div class="controls">
<select id="stemSel">{opts}</select>
<audio id="player" controls src="{default_src}" style="height:32px;width:280px"></audio>
<select id="spd"><option value="0.5">0.50x</option><option value="0.75">0.75x</option><option value="1.0" selected>1.00x</option></select>
<button id="mBoth" class="active">Fret + Note (9·E4)</button>
<button id="mFret">Fret Only</button>
<button id="mNote">Note Only</button>
</div>
<div class="wrap"><canvas id="cv"></canvas></div>
<script>
const C={payload_json},S=["E2","A2","D3","G3","B3","e4"],K=["#ef4444","#eab308","#3b82f6","#f97316","#22c55e","#a855f7"];
const p=document.getElementById("player"),cv=document.getElementById("cv"),cx=cv.getContext("2d"),nn=document.getElementById("nowNote");
let mode="both";
const sm=m=>{{mode=m;["mBoth","mFret","mNote"].forEach((id,i)=>document.getElementById(id).classList.toggle("active",["both","fret","note"][i]===m));}};
mBoth.onclick=()=>sm("both");mFret.onclick=()=>sm("fret");mNote.onclick=()=>sm("note");
stemSel.onchange=()=>{{const t=p.currentTime,pl=!p.paused;p.src=stemSel.value;p.currentTime=t;p.playbackRate=parseFloat(spd.value);if(pl)p.play();}};
spd.onchange=()=>p.playbackRate=parseFloat(spd.value);
const rs=()=>{{const d=devicePixelRatio||1;cv.width=cv.clientWidth*d;cv.height=cv.clientHeight*d;cx.setTransform(d,0,0,d,0,0);}};
addEventListener("resize",rs);rs();
function draw(){{
  const W=cv.clientWidth,H=cv.clientHeight,now=p.currentTime||0,span=18;
  const t0=Math.max(0,Math.min(Math.max(0,C.duration-span),now-span*0.25)),t1=t0+span;
  const xOf=t=>50+((t-t0)/span)*(W-62),rH=(H-44)/6,yOf=s=>20+(5-s)*rH+rH*0.5;
  cx.fillStyle="#090d12";cx.fillRect(0,0,W,H);
  for(const b of C.beats){{if(b.time<t0||b.time>t1)continue;const bx=xOf(b.time);cx.strokeStyle=b.measure>0?"rgba(88,166,255,.35)":"rgba(255,255,255,.08)";cx.beginPath();cx.moveTo(bx,18);cx.lineTo(bx,H-24);cx.stroke();}}
  for(let s=0;s<6;s++){{const y=yOf(s);cx.strokeStyle="rgba(255,255,255,.15)";cx.beginPath();cx.moveTo(50,y);cx.lineTo(W-12,y);cx.stroke();cx.fillStyle=K[s];cx.font="bold 12px monospace";cx.fillText(S[s],8,y+4);}}
  const act=[];
  for(const n of C.notes){{if(n.t+n.d<t0||n.t>t1)continue;const x1=Math.max(50,xOf(n.t)),x2=Math.min(W-12,Math.max(x1+36,xOf(n.t+n.d))),y=yOf(n.s),isN=now>=n.t-0.04&&now<=n.t+Math.max(0.18,n.d);
    if(isN)act.push(`${{S[n.s]}} f${{n.f}} (${{n.noteName}})`);
    cx.fillStyle=isN?"#fff":K[n.s];cx.beginPath();cx.roundRect(x1,y-13,x2-x1,26,5);cx.fill();
    cx.fillStyle=isN?"#0d1117":"#fff";cx.font="bold 11px monospace";
    cx.fillText(mode==="both"?`${{n.f}}·${{n.noteName}}`:(mode==="fret"?`${{n.f}}`:n.noteName),x1+4,y+4);}}
  const px=xOf(now);cx.strokeStyle="#ff4d4f";cx.lineWidth=2;cx.beginPath();cx.moveTo(px,18);cx.lineTo(px,H-24);cx.stroke();cx.lineWidth=1;
  nn.textContent=act.length?"Playing: "+act.join(" + "):"Playing: —";
  requestAnimationFrame(draw);
}}
requestAnimationFrame(draw);
cv.onclick=e=>{{const r=cv.getBoundingClientRect(),now=p.currentTime||0,span=18,t0=Math.max(0,Math.min(Math.max(0,C.duration-span),now-span*0.25));p.currentTime=t0+Math.max(0,Math.min(1,(e.clientX-r.left-50)/(cv.clientWidth-62)))*span;}};
</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")
