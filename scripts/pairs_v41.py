"""Generate blind Train pair review sheets, including unretrieved controls."""

import json
import random
import sys
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_text
from food_assistant.v41.inventory import official
from food_assistant.v41.review import candidate_scores


def build(cfg, rows, groups):
    """Hide method, scores and labels while annotating copy and capture relationships."""
    ids = [r["image_id"] for r in rows]
    pool = set(official(cfg)[0])
    pairs = {tuple(sorted((i, j))) for group in groups for i in group for j in group if i < j}
    for r in rows:
        candidates = [i for i, _ in candidate_scores(r)]
        excluded = {*candidates, r["image_id"]}
        pairs.add(tuple(sorted([r["image_id"], candidates[0]])))
        pairs.add(
            tuple(sorted([r["image_id"], next(i for i in reversed(ids) if i not in excluded)]))
        )
    cases = sorted(pairs)
    if not all(a in pool and b in pool and a != b for a, b in cases):
        raise ValueError("Expected isolated Train pairs")
    random.Random(cfg["seed"]).shuffle(cases)
    base = (Path(cfg["raw"]) / "images").resolve().as_uri()
    return TEMPLATE.replace("CASE_DATA", json.dumps(cases)).replace("BASE_URI", json.dumps(base))


TEMPLATE = """<!doctype html><meta charset=utf-8><title>V4.1 · Review</title>
<style>body{margin:3vw;background:#11212a;color:white;font:18px system-ui}
img{width:45vw;height:56vh;object-fit:contain;background:#081015}
button,select,input{padding:10px;margin:5px;font:inherit}button{cursor:pointer}</style>
<h2>Food-101 · Kiểm tra cặp ảnh <span id="counter"></span></h2>
<img id="a"> <img id="b"><p>Chỉ chọn bản sao khi hai ảnh đến từ cùng khung hình gốc.</p>
<button id="prev">←</button><select id="answer">
<option value="">Chưa chọn</option><option value="EXACT_COPY">Cùng pixel sau EXIF</option>
<option value="TRANSFORMED_COPY">Bản sao biến đổi</option>
<option value="SAME_INSTANCE">Cùng phiên, khác góc</option>
<option value="INDEPENDENT_IMAGE">Độc lập</option><option value="UNCERTAIN">Chưa rõ</option>
</select><button id="next">→</button>
<input id="author" placeholder="Mã người kiểm tra"><button id="save">Tải nhãn JSON</button>
<script>
const cases=CASE_DATA,base=BASE_URI,labels=cases.map(()=>''),el=id=>document.getElementById(id);
let i=0;
function show(){
 el('counter').textContent=(i+1)+' / '+cases.length;
 el('a').src=base+'/'+cases[i][0]+'.jpg';
 el('b').src=base+'/'+cases[i][1]+'.jpg';
 el('answer').value=labels[i];
}
el('answer').onchange=e=>labels[i]=e.target.value;
el('next').onclick=()=>{i=Math.min(i+1,cases.length-1);show()};
el('prev').onclick=()=>{i=Math.max(i-1,0);show()};
el('save').onclick=()=>{
 const author=el('author').value.trim();
 if(!author)return alert('Nhập mã người kiểm tra');
 const rows=cases.map(([left,right],n)=>({left,right,label:labels[n],author}));
 const dl=document.createElement('a');
 dl.href=URL.createObjectURL(new Blob([JSON.stringify(rows)],{type:'application/json'}));
 dl.download='review-v41.json';dl.click();
};show();
</script>"""

if __name__ == "__main__":
    cfg = json.loads(Path("configs/v41/local.json").read_text())
    groups = json.loads(Path("reports/v4.1/phase_02/metrics.json").read_text())["equal_pixels"]
    rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
    atomic_write_text(Path(cfg["output"]) / "pairs_v2.html", build(cfg, rows, groups))
