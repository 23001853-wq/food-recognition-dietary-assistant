"""Build a blind local page for reviewing V4.2 SSCD near-duplicate candidates."""

import argparse
import csv
import json
import random
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_text
from food_assistant.v41.manifest import fingerprint

SOURCE = Path("artifacts/reports/v42/kaggle-output/sscd_candidates.csv")
TARGET = Path("artifacts/reports/v43/review.html")
MINIMUM = 0.60


def select_pairs(rows, minimum, seed, maximum=float("inf"), sample=None, kept=None):
    """Return distinct pairs in [minimum, maximum), shuffled and optionally sampled."""
    pairs = sorted(
        {
            tuple(sorted((row["image_a"], row["image_b"])))
            for row in rows
            if minimum <= float(row["similarity"]) < maximum
            and (kept is None or {row["image_a"], row["image_b"]} <= kept)
        }
    )
    if not pairs or any(a == b for a, b in pairs):
        raise ValueError("Expected distinct candidate pairs")
    random.Random(seed).shuffle(pairs)
    if sample is not None and not 0 < sample <= len(pairs):
        raise ValueError("Sample exceeds available pairs")
    return pairs[:sample]


def build(pairs, images, export="review-v43.json"):
    """Render the page without exposing similarity scores or class labels."""
    return (
        TEMPLATE.replace("CASE_DATA", json.dumps(pairs))
        .replace("BASE_URI", json.dumps(images.resolve().as_uri()))
        .replace("EXPORT_NAME", json.dumps(export))
        .replace("STORE_KEY", json.dumps("review-v43-" + fingerprint(pairs)[:16]))
    )


TEMPLATE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<title>V4.3 · Duyệt cặp ảnh</title>
<style>body{margin:2vh 3vw;background:#11212a;color:white;font:17px system-ui}
h2{margin:.3em 0}.pair{display:flex;gap:1vw}
img{width:50%;height:58vh;object-fit:contain;background:#081015}
button,input{padding:9px 12px;margin:4px;font:inherit;cursor:pointer}
button.on{background:#ffd54a;outline:3px solid white}#error{color:#ff9d8a}</style>
<h2>Cặp <span id="counter"></span> · đã duyệt <span id="done"></span></h2>
<div class="pair"><img id="a" alt="Ảnh trái"><img id="b" alt="Ảnh phải"></div>
<p id="error"></p><div id="choices"></div>
<p><button id="prev">← Trước</button><button id="next">Sau →</button>
<button id="todo">Cặp chưa duyệt</button>
<input id="author" placeholder="Mã người duyệt"><button id="save">Tải nhãn JSON</button>
<label>Nhập lại JSON <input id="load" type="file" accept=".json"></label></p>
<p>Phím 1–5 để chọn và sang cặp kế tiếp, ← → để di chuyển. Nhãn tự lưu trong trình duyệt này.</p>
<script>
const cases=CASE_DATA,base=BASE_URI,key=STORE_KEY,el=id=>document.getElementById(id);
const options=[['EXACT_COPY','Giống hệt'],
 ['TRANSFORMED_COPY','Bản sao đã sửa (cắt, đổi cỡ, màu)'],
 ['SAME_INSTANCE','Cùng một đĩa, chụp khác'],
 ['INDEPENDENT_IMAGE','Khác nhau'],['UNCERTAIN','Chưa rõ']];
let state={labels:{},author:'',i:0};
try{state=Object.assign(state,JSON.parse(localStorage.getItem(key)||'{}'))}
catch(e){el('error').textContent='Không đọc được nhãn đã lưu, hãy nhập lại JSON.'}
const id=n=>cases[n].join('|');
function store(){
 try{localStorage.setItem(key,JSON.stringify(state))}
 catch(e){el('error').textContent='Trình duyệt không tự lưu được, hãy tải JSON thường xuyên.'}
}
options.forEach(([value,text],n)=>{
 const button=document.createElement('button');
 button.textContent=(n+1)+'. '+text;button.dataset.value=value;
 button.onclick=()=>choose(n);el('choices').append(button);
});
function show(){
 const [a,b]=cases[state.i];
 el('counter').textContent=(state.i+1)+' / '+cases.length;
 el('done').textContent=cases.filter((_,n)=>state.labels[id(n)]).length;
 el('a').src=base+'/'+a+'.jpg';el('b').src=base+'/'+b+'.jpg';
 for(const button of el('choices').children)
  button.classList.toggle('on',button.dataset.value===state.labels[id(state.i)]);
}
function move(step){
 state.i=Math.min(Math.max(state.i+step,0),cases.length-1);store();show();
}
function choose(n){state.labels[id(state.i)]=options[n][0];move(1)}
el('a').onerror=el('b').onerror=()=>el('error').textContent='Không mở được ảnh của cặp này.';
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('todo').onclick=()=>{
 const n=cases.findIndex((_,n)=>!state.labels[id(n)]);
 if(n<0)alert('Đã duyệt hết.');else move(n-state.i);
};
el('author').value=state.author;
el('author').oninput=e=>{state.author=e.target.value;store()};
document.onkeydown=e=>{
 if(e.target.id==='author'||e.repeat||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key>='1'&&e.key<='5')choose(Number(e.key)-1);
 else if(e.key==='ArrowLeft')move(-1);
 else if(e.key==='ArrowRight')move(1);
};
el('save').onclick=()=>{
 const author=state.author.trim();
 if(!author)return alert('Nhập mã người duyệt');
 const missing=cases.filter((_,n)=>!state.labels[id(n)]).length;
 if(missing&&!confirm('Còn '+missing+' cặp chưa duyệt. Vẫn tải bản dở dang?'))return;
 const rows=cases.map(([left,right],n)=>({left,right,label:state.labels[id(n)]||'',author}));
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([JSON.stringify(rows)],{type:'application/json'}));
 link.download=EXPORT_NAME;link.click();
};
el('load').onchange=async e=>{
 try{
  const rows=JSON.parse(await e.target.files[0].text()),known=new Set(cases.map((_,n)=>id(n)));
  const allowed=new Set(options.map(o=>o[0]).concat(''));
  if(rows.some(r=>!known.has(r.left+'|'+r.right)||!allowed.has(r.label)))throw Error();
  for(const r of rows)if(r.label)state.labels[r.left+'|'+r.right]=r.label;
  state.author=rows[0].author;el('author').value=state.author;store();show();
 }catch(error){alert('File JSON không khớp với bộ cặp này.')}
};
show();
</script></html>"""


def main():
    """Write the review page from downloaded Kaggle candidates and local images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--minimum", type=float, default=MINIMUM)
    parser.add_argument("--maximum", type=float, default=float("inf"))
    parser.add_argument("--sample", type=int)
    parser.add_argument("--release", type=Path, help="Only pairs whose images are both kept")
    options = parser.parse_args()
    if options.target.exists():
        raise FileExistsError("Choose a new --target to preserve the existing questionnaire")
    kept = None
    if options.release:
        records = json.loads((options.release / "manifest.json").read_text(encoding="utf-8"))
        kept = {row["image_id"] for row in records}
    cfg = json.loads(Path("configs/v41/local.json").read_text())
    images = Path(cfg["raw"]) / "images"
    with options.source.open(newline="", encoding="utf-8") as stream:
        pairs = select_pairs(
            csv.DictReader(stream),
            options.minimum,
            cfg["seed"],
            options.maximum,
            options.sample,
            kept,
        )
    missing = [i for pair in pairs for i in pair if not (images / f"{i}.jpg").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, first {missing[0]}")
    options.target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(options.target, build(pairs, images, f"{options.target.stem}.json"))
    print(options.target.resolve(), len(pairs), "pairs")


if __name__ == "__main__":
    main()
