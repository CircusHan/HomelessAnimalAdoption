"""Frozen SigLIP 2 image embeddings for downloaded intake photos (resumable).

Reads the photo collector's manifest read-only; never touches the downloader.
Output: artifacts/photo_emb/part_*.npz (animal_id, 768-d L2-normalised pooled embedding).
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME', str(ROOT / 'tmp/huggingface'))
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np, torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from transformers import SiglipVisionModel

ImageFile.LOAD_TRUNCATED_IMAGES = False
PHOTO = ROOT / 'data/private_snapshots/report-2026-12-20/photos'
OUT = ROOT / 'v2/artifacts/photo_emb'
MODEL = str(next((ROOT / 'tmp/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots').iterdir()))
MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32); STD = MEAN  # SigLIP normalisation


def load_manifest():
    rec = {}
    with open(PHOTO / 'manifest.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:      # tolerate a line being written concurrently
                continue
            if r.get('status') == 'downloaded' and r.get('path'):
                rec[r['animal_id']] = r['path']
    return rec


class Photos(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        aid, path = self.items[i]
        try:
            with Image.open(PHOTO / path) as im:
                im.draft('RGB', (448, 448))            # fast JPEG down-scaling at decode time
                im = im.convert('RGB').resize((224, 224), Image.BICUBIC)
            x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
            return aid, torch.from_numpy(x.transpose(2, 0, 1)), True
        except Exception:
            return aid, torch.zeros(3, 224, 224), False


def main(limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in OUT.glob('part_*.npz'):
        done.update(np.load(p, allow_pickle=True)['ids'].tolist())
    items = sorted((a, p) for a, p in load_manifest().items() if a not in done)
    if limit: items = items[:limit]
    print(f'todo {len(items)} done {len(done)}', flush=True)
    if not items: return
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SiglipVisionModel.from_pretrained(MODEL, local_files_only=True).to(dev).eval()
    if dev == 'mps': model = model.half()
    dl = DataLoader(Photos(items), batch_size=96, num_workers=5, persistent_workers=True)
    ids, embs, bad, t0, part = [], [], [], time.time(), len(list(OUT.glob('part_*.npz')))
    def flush():
        nonlocal ids, embs, part
        if ids:
            tmp = OUT / f'tmp_{part:04d}.npz'
            np.savez(tmp, ids=np.array(ids), emb=np.concatenate(embs).astype(np.float16))
            tmp.rename(OUT / f'part_{part:04d}.npz'); part += 1; ids, embs = [], []
    n = 0
    with torch.inference_mode():
        for aid, x, ok in dl:
            x = x.to(dev); x = x.half() if dev == 'mps' else x
            e = model(pixel_values=x).pooler_output.float()
            e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            ok = ok.numpy()
            ids += [a for a, k in zip(aid, ok) if k]; embs.append(e[ok]); bad += [a for a, k in zip(aid, ok) if not k]
            n += len(aid)
            if len(ids) >= 9600: flush()
            if (n // 96) % 20 == 0: print(f'{n}/{len(items)} {n/(time.time()-t0):.1f} img/s bad={len(bad)}', flush=True)
    flush()
    with open(OUT / 'decode_failures.txt', 'a') as f: f.write('\n'.join(bad) + ('\n' if bad else ''))
    print('finished', n, 'bad', len(bad), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
