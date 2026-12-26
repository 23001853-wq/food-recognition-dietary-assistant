"""Find SSCD near-duplicate candidates over all Food-101 images.

Use only sscd_candidates.csv. Do NOT train on manifest_v4.2.csv: it ignores the candidates,
so near duplicates cross its splits. The reviewed split is data/splits/v4.3-r1.
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu==1.13.2'], check=True)
import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

ROOTS = list(Path('/kaggle/input').glob('**/meta/classes.txt'))
if len(ROOTS) != 1:
    raise RuntimeError(f'Expected one Food-101 source, found {len(ROOTS)}')
RAW = ROOTS[0].parent.parent
WORK = Path('/kaggle/working/sscd_full101')
WORK.mkdir(parents=True, exist_ok=True)
classes = ROOTS[0].read_text().splitlines()
ids = sorted(f'{label}/{p.stem}' for label in classes for p in (RAW / 'images' / label).glob('*.jpg'))
if len(classes) != 101 or len(ids) != 101000 or any(sum(i.startswith(f'{c}/') for i in ids) != 1000 for c in classes):
    raise RuntimeError(f'Food-101 inventory mismatch: classes={len(classes)} images={len(ids)}')
if not torch.cuda.is_available():
    raise RuntimeError('Kaggle GPU is required')
weights = WORK / 'sscd_disc_mixup.torchscript.pt'
url = 'https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt'
if not weights.exists():
    torch.hub.download_url_to_file(url, str(weights), progress=False)
hash_value = hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest()
if hash_value != '9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56':
    raise RuntimeError('SSCD checkpoint digest mismatch')
device = 'cuda'
model = torch.jit.load(str(weights), map_location=device).eval()
transform = T.Compose([T.Resize((320, 320)), T.ToTensor()])
vectors = np.empty((len(ids), 512), dtype=np.float32)
start = time.time()
with torch.inference_mode():
    for offset in range(0, len(ids), 32):
        batch_ids = ids[offset:offset + 32]
        images = []
        for image_id in batch_ids:
            path = RAW / 'images' / f'{image_id}.jpg'
            with Image.open(path) as image:
                images.append(transform(ImageOps.exif_transpose(image).convert('RGB')))
        features = model(torch.stack(images).to(device)).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        if not np.isfinite(features).all() or np.any(norms == 0):
            raise RuntimeError(f'Invalid SSCD vector at {offset}')
        vectors[offset:offset + len(batch_ids)] = features / norms
        if (offset // 32) % 100 == 0:
            print(json.dumps({'stage':'sscd','processed':offset+len(batch_ids),'total':len(ids)}), flush=True)
index = faiss.IndexFlatIP(512)
index.add(vectors)
scores, neighbors = index.search(vectors, 6)
class_id = {name: i for i, name in enumerate(classes)}
pairs = {}
for i, image_id in enumerate(ids):
    for score, j in zip(scores[i], neighbors[i]):
        if j < 0 or j == i:
            continue
        a, b = sorted((image_id, ids[int(j)]))
        key = (a, b)
        record = {'image_a':a,'class_a':a.split('/')[0],'image_b':b,'class_b':b.split('/')[0],
                  'similarity':float(score),'label_relation':'same_label' if a.split('/')[0] == b.split('/')[0] else 'different_label',
                  'review_status':'candidate_unverified'}
        if key not in pairs or record['similarity'] > pairs[key]['similarity']:
            pairs[key] = record
candidates = sorted(pairs.values(), key=lambda r:(-r['similarity'],r['image_a'],r['image_b']))
with (WORK/'sscd_candidates.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(candidates[0])); writer.writeheader(); writer.writerows(candidates)
# New stratified split after full-pool SSCD. Keep every image; use deterministic per-class shuffle.
rows=[]
for label in classes:
    members=[i for i in ids if i.startswith(f'{label}/')]
    members.sort(key=lambda i:hashlib.sha256(f'food101-v42-seed42:{i}'.encode()).digest())
    assignment={i:('train' if n<675 else 'val' if n<750 else 'test') for n,i in enumerate(members)}
    rows.extend({'image_id':i,'class_key':label,'split':assignment[i]} for i in members)
rows.sort(key=lambda r:r['image_id'])
with (WORK/'manifest_v4.2.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=['image_id','class_key','split']);writer.writeheader();writer.writerows(rows)
summary={'status':'PASS','method':'SSCD-only','images_processed':len(ids),'classes':len(classes),
         'split_counts':{s:sum(r['split']==s for r in rows) for s in ('train','val','test')},
         'per_class_split':{'train':675,'val':75,'test':250},'unique_candidate_pairs':len(candidates),
         'same_label_pairs':sum(r['label_relation']=='same_label' for r in candidates),
         'different_label_pairs':sum(r['label_relation']=='different_label' for r in candidates),
         'duplicate_threshold_calibrated':False,'human_verified':False,'images_removed':0,
         'source_old_split_used':False,'device':torch.cuda.get_device_name(),'sscd_sha256':hash_value,
         'seconds':time.time()-start}
(WORK/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)



