"""Builds tutorial/ACoBA_PaperScale.ipynb: the original paper's experiments (IMDb LSTM,
ResNet-34 on CIFAR-10) at full scale, for a local Jupyter with a GPU."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Paper-scale experiments (same setting as Kobayashi & Iiduka, 2020)

Yeh notebook original CoBA paper ke dono experiments poore size par chalata hai, aur un mein ACoBA bhi shamil karta hai.

| | Text classification (paper Sec. 4.1) | Image classification (paper Sec. 4.2) |
|---|---|---|
| Data | IMDb, 25k train / 25k test | CIFAR-10, 50k train / 10k test |
| Model | LSTM + affine layer, sigmoid output | ResNet-34 (7×7 conv stem) |
| Loss | binary cross entropy, eq. (13) | cross entropy, eq. (14) |
| Step size | α = 10⁻² (constant) | α = 10⁻³ (constant) |
| Epochs | 100 | 200 |
| β₁, β₂ | 0.9, 0.999 | 0.9, 0.999 |
| CoBA | λ = 2, M = 10⁻⁴, a = 1+10⁻⁵ | λ = 2, M, a per rule (paper Fig. 5 legend) |
| Optimizers | AdaGrad, RMSProp, Adam, AMSGrad, CoBA (HZ/HS/FR/PRP/DY) **+ ACoBA (HZ/HS/FR/PRP/DY)** | same |

**Paper mein jo nahi likha, woh hum ne khud chuna:** batch size (128), IMDb vocabulary (20,000 words) aur review length (200 tokens). Paper mein yeh teeno nahi diye gaye.

**Zaroori:** yeh notebook `AcoBA_CG` folder mein, `coba_project` ke saath, rakhein. Code wahi hai jo `ACoBA_Jupyter.ipynb` ne banaya tha.

**Waqt:** IMDb ke 14 runs shayad 1–3 ghante lein. ResNet-34 ke 14 runs (har ek 200 epochs) kai ghante lenge, shayad raat bhar. Step 2 ka chhota test har run ka asal waqt bata dega. Notebook resume karta hai: band ho jaye to dobara chalayein, jo runs poore ho chuke woh skip honge.
""")

md("## Step 0: Settings")
code(r"""
SMOKE    = True      # True = pehle har task ka 1-epoch test (waqt ka andaza). Phir False karein.
PARALLEL = 1         # ek waqt mein kitne runs (ek GPU par 1 rakhein)
SEEDS    = [0]       # paper ne 1 run dikhaya; zyada seeds ke liye [0, 1]
EPOCHS   = {'imdb': 100, 'cifar': 200}
BS       = 128

import os, sys, subprocess, time, json, glob
if 'NB_HOME' not in globals():
    NB_HOME = os.getcwd()
PROJECT = os.path.join(NB_HOME, 'coba_project')
assert os.path.isdir(os.path.join(PROJECT, 'coba')), 'coba_project folder nahi mila: yeh notebook AcoBA_CG folder mein rakhein'
os.chdir(PROJECT)
PY = f'"{sys.executable}"'
OUT = 'results_paper_smoke' if SMOKE else 'results_paper'
os.makedirs('logs', exist_ok=True)

def py(args):
    p = subprocess.run(f'{PY} {args}', shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-6000:])
    if p.returncode != 0:
        raise RuntimeError(f'command failed: {args}')

import torch
assert torch.cuda.is_available(), 'GPU nahi mila: Kernel > Change Kernel se GPU wala environment chunein'
print('Project:', PROJECT, '| GPU:', torch.cuda.get_device_name(0), '| results ->', OUT)
""")

md("## Step 1: Unit tests (9 PASS aane chahiyein)")
code(r"""
py('tests/test_optimizers.py')
""")

md(r"""
## Step 2: IMDb download (~80 MB) aur tayyari
Pehli dafa download + extract + tokenise mein 5–15 minute lag sakte hain. Us ke baad `data/imdb_v20000_L200.npz` cache ban jata hai aur har run foran data load karta hai.
""")
code(r"""
import urllib.request, tarfile
IMDB = os.path.join('data', 'aclImdb')
if not os.path.exists(os.path.join('data', 'imdb_v20000_L200.npz')):
    if not os.path.isdir(IMDB):
        tgz = os.path.join('data', 'aclImdb_v1.tar.gz')
        if not os.path.exists(tgz):
            print('downloading IMDb ...', flush=True)
            urllib.request.urlretrieve('https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz', tgz)
        print('extracting ...', flush=True)
        with tarfile.open(tgz) as tf:
            tf.extractall('data')
    print('tokenising (one time) ...', flush=True)
    sys.path.insert(0, PROJECT)
    from coba import data as D
    xtr, ytr, xte, yte = D.imdb(IMDB)
    print('IMDb ready:', tuple(xtr.shape), tuple(xte.shape))
else:
    print('IMDb cache already present')
""")

md(r"""
## Step 3: Runner (resume ke saath)
Har run ka log `logs/` mein hai. Lamba run chal raha ho to Step 6 wala cell kisi bhi waqt chala kar progress dekh sakte hain.
""")
code(r"""
import concurrent.futures as cf

def result_path(cmd):
    a = cmd.split()
    get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    return os.path.join(OUT, get('--task'), f"{get('--opt')}{get('--tag', '')}_s{get('--seed', '0')}.json")

def run_jobs(cmds, parallel=PARALLEL):
    todo = [c for c in cmds if not os.path.exists(result_path(c))]
    print(f'{len(cmds)} jobs, {len(cmds) - len(todo)} already done, {len(todo)} to run', flush=True)
    def one(c):
        t = time.time(); rp = result_path(c)
        name = os.path.basename(os.path.dirname(rp)) + '/' + os.path.basename(rp)[:-5]
        with open(os.path.join('logs', 'paper__' + name.replace('/', '__') + '.log'), 'w') as fh:
            r = subprocess.run(f'{PY} {c} --out {OUT} --device cuda --bs {BS}', shell=True,
                               stdout=fh, stderr=subprocess.STDOUT)
        return name, r.returncode, time.time() - t
    with cf.ThreadPoolExecutor(parallel) as ex:
        for i, (name, rc, dt) in enumerate(ex.map(one, todo), 1):
            print(f'[{i}/{len(todo)}] {name:30s} {"OK" if rc == 0 else "FAILED (see logs/)"}  {dt/60:.1f} min', flush=True)

OPTS = ['AdaGrad', 'RMSProp', 'Adam', 'AMSGrad', 'CoBA-HZ', 'CoBA-HS', 'CoBA-FR', 'CoBA-PRP', 'CoBA-DY',
        'ACoBA-HZ', 'ACoBA-HS', 'ACoBA-FR', 'ACoBA-PRP', 'ACoBA-DY']
# CoBA on CIFAR-10: (M, a) per rule, as in the legend of the paper's Figure 5
COBA_CIFAR = {'HZ': (1e-2, 1 + 1e-4), 'HS': (1e-5, 1 + 1e-5), 'FR': (1e-2, 1 + 1e-5),
              'PRP': (1e-4, 1 + 1e-4), 'DY': (1e-3, 1 + 1e-7)}

def jobs_for(task):
    ep = 1 if SMOKE else EPOCHS[task]
    opts = ['AMSGrad', 'CoBA-HZ', 'ACoBA-HZ'] if SMOKE else OPTS
    base = (f'experiments/train.py --task imdb --imdb_path {IMDB} --lr 1e-2 --hidden 128' if task == 'imdb'
            else 'experiments/train.py --task cifar --arch resnet34 --lr 1e-3')
    out = []
    for s in SEEDS:
        for o in opts:
            extra = ''
            if o.startswith('CoBA-'):
                M, a = (1e-4, 1 + 1e-5) if task == 'imdb' else COBA_CIFAR[o.split('-')[1]]
                extra = f' --M {M} --a {a} --sync_free'
            out.append(f'{base} --epochs {ep} --opt {o} --seed {s}{extra}')
    return out
print('SMOKE =', SMOKE, '| example job:', jobs_for('cifar')[1])
""")

md(r"""
## Step 4: IMDb (LSTM), paper Figures 1–4
`SMOKE = True`: 3 optimizers × 1 epoch (~1–3 minute). `SMOKE = False`: 14 optimizers × 100 epochs.
""")
code(r"""
run_jobs(jobs_for('imdb'))
""")

md(r"""
## Step 5: CIFAR-10 (ResNet-34), paper Figures 5–8
`SMOKE = True`: 3 optimizers × 1 epoch. `SMOKE = False`: 14 optimizers × 200 epochs (sab se lamba hissa).
""")
code(r"""
run_jobs(jobs_for('cifar'))
""")

md(r"""
## Step 6: Progress / waqt ka andaza
Har run ki aakhri epoch line dikhata hai. SMOKE run ke baad `time` dekh kar poori run ka andaza lagayein: IMDb ka waqt × 100 aur CIFAR ka × 200.
""")
code(r"""
for f in sorted(glob.glob(os.path.join('logs', 'paper__*.log')), key=os.path.getmtime)[-6:]:
    lines = [l for l in open(f, encoding='utf-8', errors='ignore') if l.startswith('{')]
    if lines:
        r = json.loads(lines[-1])
        print(f"{os.path.basename(f)[7:-4]:32s} epoch {r['epoch']:3d}  loss {r['train_loss']:.4f}  "
              f"test acc {100*r['test_acc']:.2f}%  time {r['time']:.0f}s  ({r['time']/r['epoch']:.1f} s/epoch)")
""")

md(r"""
## Step 7: Paper jaise figures aur table
Original paper ki tarah chaar panels: training loss vs epoch, loss vs time, training accuracy vs epoch, accuracy vs time. Files `paper/figures/paper_imdb.pdf`, `paper_cifar.pdf` aur `paper/tables/paper_scale.tex` mein save hoti hain.
""")
code(r"""
py(f'experiments/make_paper_figures.py --res {OUT}')
from IPython.display import Image, display
for t in ['imdb', 'cifar']:
    p = os.path.join('paper', 'figures', f'paper_{t}.png')
    if os.path.exists(p):
        display(Image(filename=p))
""")

md(r"""
## Step 8: Aage kya
1. SMOKE test theek chale to Step 0 mein `SMOKE = False` karein, Step 0 aur Step 3 dobara chalayein, phir Step 4 aur Step 5.
2. Sab runs poore hone par Claude ko batayein. Woh `results_paper/` folder se results padh kar paper mein "paper-scale" section aur figures jor dega.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(__file__), "..", "ACoBA_PaperScale.ipynb")
nbf.write(nb, out)
print("written", out, len(C), "cells")
