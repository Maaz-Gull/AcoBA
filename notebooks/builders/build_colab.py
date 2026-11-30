"""Builds tutorial/ACoBA_Colab.ipynb: a self-contained Google Colab notebook that
writes every source file with %%writefile and runs the whole pipeline step by step."""
import os
import nbformat as nbf

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")   # repository root
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))


def wf(path, note):
    src = open(os.path.join(ROOT, path)).read()
    md(note)
    code(f"%%writefile {path}\n{src}")


md(r"""
# CoBA → ACoBA: complete code for Google Colab (step by step)

**Paper 1 (original):** Kobayashi & Iiduka, *Conjugate-gradient-based Adam for stochastic optimization and its application to deep learning* (arXiv:2003.00231).
**Paper 2 (new):** *ACoBA: Smoothed Conjugate Directions, Hypergradient Step Sizes, and an Efficient Implementation for Conjugate-Gradient-Based Adam*.

**Is notebook ko kaise chalayein:**
1. `Runtime → Change runtime type → T4 GPU → Save`
2. Upar se neeche har cell ek ek kar ke chalayein (Shift+Enter), ya `Runtime → Run all`.
3. **Step 0** mein `QUICK = True` rakhein to sab kuch ~10–15 minute mein ek chhoti test run ki tarah chalega. Paper wale poore experiments ke liye `QUICK = False` karein.
4. Results Google Drive mein save hote hain. Agar Colab disconnect ho jaye to notebook dobara chalayein: jo runs poore ho chuke, woh skip ho jayenge (resume).

| Step | Kya hota hai |
|---|---|
| 0 | Settings, GPU check, Drive mount |
| 1–5 | Library ki files: CG formulas, CoBA, **ACoBA**, models, data |
| 6–10 | Experiment scripts: training, convex regret, γ fidelity, timing, figures |
| 11 | Unit tests |
| 12 | Data download (CIFAR-10, MNIST) |
| 13–17 | Experiments chalana |
| 18 | Figures aur tables banana, dekhna |
| 19 | (Optional) Paper-scale: IMDb + ResNet-34 |
| 20 | (Optional) Paper ka PDF compile |
""")

md(r"""
## Step 0: Settings, GPU check aur Google Drive

* `USE_DRIVE = True`: project Drive mein `MyDrive/coba_project` mein banega (disconnect par results safe rahenge).
* `QUICK = True`: chhoti test run (2 epochs, 1 seed, chand optimizers). `False` = paper ki settings (20 epochs, 3/2 seeds, 14 optimizers).
""")
code(r"""
USE_DRIVE = True     # results ko Google Drive mein save karna
QUICK     = True     # True = jaldi test run, False = paper ki poori settings
PARALLEL  = 2        # ek waqt mein kitne training runs (T4 GPU par 2 theek hai)

import os, subprocess, sys
try:
    import google.colab  # noqa
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if USE_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT = '/content/drive/MyDrive/coba_project'
else:
    PROJECT = os.path.abspath('coba_project')

for d in ['coba', 'experiments', 'scripts', 'tests', 'data', 'results', 'paper']:
    os.makedirs(os.path.join(PROJECT, d), exist_ok=True)
os.chdir(PROJECT)
print('Project folder:', PROJECT)

import torch
print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (Runtime > Change runtime type > T4 GPU)')
""")

wf("coba/cg_params.py", r"""
## Step 1: Conjugate-gradient parameters $\gamma_t$ (`coba/cg_params.py`)

Paper ki equations (8)–(12): HS, FR, PRP, DY, HZ. Har rule sirf 6 numbers (inner products) se banta hai: $\|g\|^2,\langle g,y\rangle,\langle g,d\rangle,\langle d,y\rangle,\|y\|^2,\|g_{t-1}\|^2$, jahan $y_t=g_t-g_{t-1}$.

* `gamma_paper`: bilkul paper jaisa (CoBA ke liye).
* `gamma_classical`: textbook sign ke saath (ACoBA ke liye). Paper mein FR/PRP ka sign ulta aata hai, kyunki paper $d=-p$ store karta hai.
""")

wf("coba/coba.py", r"""
## Step 2: CoBA (paper ka Algorithm 1, line by line) (`coba/coba.py`)

| Line | Algorithm 1 |
|---|---|
| 4 | $g_t=\nabla f_t(x_t)$ |
| 5 | $\gamma_t$ (HS/FR/PRP/DY/HZ) |
| 6 | $d_t=g_t-\frac{M}{t^a}\gamma_t d_{t-1}$ |
| 7 | $m_t=\beta_1 m_{t-1}+(1-\beta_1)d_t$ |
| 8 | $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$ |
| 9 | $\hat v_t=\max(\hat v_{t-1},v_t)$ |
| 10–11 | $x_{t+1}=x_t-\alpha_t\,m_t/(\sqrt{\hat v_t}+\epsilon)$ |
""")

wf("coba/acoba.py", r"""
## Step 3: ACoBA, naye paper ka optimizer (`coba/acoba.py`)

CoBA paper ke conclusion ke teen future-work points aur un ka hal:

| Future work | ACoBA mein |
|---|---|
| **F2**: behtar stochastic CG direction | $\gamma_t$ gradients ke EMA se (bias 19×–190× kam), $[0,\Gamma]$ clip, sahi sign, $c_t=M/t^{a}$ with $a\ge 1/2$, $v_t$ from $d_t$ |
| **F3**: behtar step size | $\alpha_t=\alpha\eta_t$, $\log\eta_t \mathrel{+}= \frac{\kappa}{t^p}\,\mathrm{EMA}(\cos(g_t,u_{t-1}))$ |
| **F1**: tez implementation | saare parameters ek flat buffer mein, sirf zaroori inner products, koi GPU→CPU sync nahi |
""")

wf("coba/models.py", r"""
## Step 4: Models (`coba/models.py`)
LSTM classifier (paper Sec. 4.1), CIFAR ResNet (ResNet-8/20), aur ResNet-34 (paper Sec. 4.2).
""")

wf("coba/data.py", r"""
## Step 5: Data loaders (`coba/data.py`)
CIFAR-10, row-by-row MNIST (LSTM ke liye), aur IMDb (paper ka text dataset).
""")

wf("coba/__init__.py", r"""
### Step 5b: Package file (`coba/__init__.py`)
`make_optimizer(name, ...)` naam se optimizer banata hai: `AdaGrad, RMSProp, Adam, AMSGrad, CoBA-HZ, ..., ACoBA-PRP`.
""")

wf("experiments/train.py", r"""
## Step 6: Training script (`experiments/train.py`)
Har run ke baad `results/<task>/<optimizer>_s<seed>.json` mein har epoch ka loss, accuracy, time aur diagnostics save hote hain. `--opt AMSGrad-cos` = AMSGrad + cosine schedule.
""")

wf("experiments/exp0_convex_regret.py", r"""
## Step 7: Convex regret experiment (`experiments/exp0_convex_regret.py`)
Theorem check: online logistic regression par average regret $R(T)/T \to 0$.
""")

wf("experiments/exp1_direction_fidelity.py", r"""
## Step 8: γ fidelity experiment (`experiments/exp1_direction_fidelity.py`)
Ek fixed trajectory par deterministic $\gamma^\star_t$ ko raw (CoBA), smoothed (ACoBA) aur same-batch estimators se compare karta hai (paper Table 1, Figure 1).
""")

wf("experiments/exp4_timing.py", r"""
## Step 9: Timing (`experiments/exp4_timing.py`)
Sirf `optimizer.step()` ka waqt: AMSGrad vs CoBA vs ACoBA (paper Table 6).
""")

wf("experiments/make_figures.py", r"""
## Step 10: Figures aur tables (`experiments/make_figures.py`)
`results/` ki JSON files se paper ke saare figures (`paper/figures/*.pdf`) aur LaTeX tables (`paper/tables/*.tex`) banata hai.
""")

wf("scripts/prepare_data.py", r"""
### Step 10b: Data download script (`scripts/prepare_data.py`)
""")

wf("tests/acoba_ref.py", r"""
## Step 11: Unit tests
Pehle reference implementation (test ke liye), phir tests.
""")
wf("tests/test_optimizers.py", r"""
### Step 11b: Test file
* CoBA(M=0) == PyTorch AMSGrad
* ACoBA (sab kuch off) == AMSGrad
* flat == non-flat
* fast ACoBA == reference ACoBA
""")
code(r"""
!python tests/test_optimizers.py
""")

md(r"""
## Step 12: Data download (CIFAR-10 + MNIST)
Pehli dafa ~2–3 minute lagte hain. Agar files pehle se Drive mein hain to skip ho jata hai.
""")
code(r"""
if not (os.path.exists('data/cifar10.npz') and os.path.exists('data/mnist.npz')):
    !python scripts/prepare_data.py
else:
    print('Data already present:', os.listdir('data'))
""")

md(r"""
## Step 13: Experiment runner (resume ke saath)
Yeh helper har command chalata hai, lekin agar us ki result file pehle se maujood hai to skip kar deta hai. Is liye disconnect ke baad notebook dobara chalane par kaam wahin se shuru hota hai.
""")
code(r"""
import concurrent.futures as cf, time, json

def result_path(cmd):
    a = cmd.split()
    get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    tag = get('--tag', '')
    return f"results/{get('--task')}/{get('--opt')}{tag}_s{get('--seed', '0')}.json"

def run_jobs(cmds, parallel=PARALLEL):
    todo = [c for c in cmds if not os.path.exists(result_path(c))]
    print(f'{len(cmds)} jobs, {len(cmds) - len(todo)} already done, {len(todo)} to run')
    os.makedirs('logs', exist_ok=True)
    def one(c):
        t = time.time()
        rp = result_path(c)
        name = rp.split('/')[1] + '/' + os.path.basename(rp)[:-5]
        with open('logs/' + name.replace('/', '__') + '.log', 'w') as fh:
            r = subprocess.run(c, shell=True, stdout=fh, stderr=subprocess.STDOUT)
        return name, r.returncode, time.time() - t
    with cf.ThreadPoolExecutor(parallel) as ex:
        for i, (name, rc, dt) in enumerate(ex.map(one, todo), 1):
            print(f'[{i}/{len(todo)}] {name:38s} {"OK" if rc == 0 else "FAILED (see logs/)"}  {dt/60:.1f} min', flush=True)

OPTS = ['AdaGrad', 'RMSProp', 'Adam', 'AMSGrad', 'CoBA-HZ', 'CoBA-HS', 'CoBA-FR', 'CoBA-PRP', 'CoBA-DY',
        'ACoBA-HZ', 'ACoBA-HS', 'ACoBA-FR', 'ACoBA-PRP', 'ACoBA-DY']
if QUICK:
    OPTS_RUN, SEEDS_LSTM, SEEDS_CIFAR, EP = ['AMSGrad', 'CoBA-HZ', 'ACoBA-HZ', 'ACoBA-PRP'], [0], [0], 2
    LSTM = 'python experiments/train.py --task mnist_lstm --n_train 4000 --n_test 2000'
    CIFAR = 'python experiments/train.py --task cifar --depth 8 --n_train 2000 --n_test 1000'
else:
    OPTS_RUN, SEEDS_LSTM, SEEDS_CIFAR, EP = OPTS, [0, 1, 2], [0, 1], 20
    LSTM = 'python experiments/train.py --task mnist_lstm --n_train 20000 --n_test 5000'
    CIFAR = 'python experiments/train.py --task cifar --depth 8 --n_train 10000 --n_test 5000'
print('QUICK =', QUICK, '| optimizers:', OPTS_RUN)
""")

md(r"""
## Step 14: Convex regret aur γ fidelity (dono ~1–2 minute)
""")
code(r"""
!python experiments/exp0_convex_regret.py
!python experiments/exp1_direction_fidelity.py
""")

md(r"""
## Step 15: LSTM experiments (paper Table 2, Figure 3) + ablation (Table 3)
QUICK mode mein ~3 minute. Full mode mein 14 optimizers × 3 seeds + 12 ablation runs (GPU par lagbhag 1 ghanta).
""")
code(r"""
jobs = [f'{LSTM} --epochs {EP} --opt {o} --seed {s}' for s in SEEDS_LSTM for o in OPTS_RUN]
for s in SEEDS_LSTM:
    B = f'{LSTM} --epochs {EP} --opt ACoBA-HZ --seed {s}'
    jobs += [f'{B} --no_smooth --tag _nosmooth', f'{B} --no_adapt --tag _noadapt',
             f'{B} --no_clip --tag _noclip', f'{B} --second_moment g --tag _vg']
run_jobs(jobs)
""")

md(r"""
## Step 16: ResNet on CIFAR-10 (paper Table 4, Figure 4)
QUICK mode mein ~3 minute. Full mode mein 14 optimizers × 2 seeds.
""")
code(r"""
jobs = [f'{CIFAR} --epochs {EP} --opt {o} --seed {s}' for s in SEEDS_CIFAR for o in OPTS_RUN]
run_jobs(jobs)
""")

md(r"""
## Step 17: Step-size schedule comparison (paper Table 5) aur timing (Table 6)
""")
code(r"""
jobs = []
for s in SEEDS_LSTM:
    jobs += [f'{LSTM} --epochs {EP} --opt AMSGrad-cos --seed {s}',
             f'{LSTM} --epochs {EP} --opt ACoBA-HZ-cos --no_adapt --tag _noadapt --seed {s}']
for s in SEEDS_CIFAR:
    jobs += [f'{CIFAR} --epochs {EP} --opt AMSGrad-cos --seed {s}',
             f'{CIFAR} --epochs {EP} --opt ACoBA-HZ-cos --no_adapt --tag _noadapt --seed {s}',
             f'{CIFAR} --epochs {EP} --opt ACoBA-HZ --no_adapt --tag _noadapt --seed {s}']
run_jobs(jobs)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
!python experiments/exp4_timing.py --device {dev}
""")

md(r"""
## Step 18: Figures aur tables banana aur dekhna
""")
code(r"""
import shutil, glob
t = 'results/timing'
if os.path.exists(f'{t}/timing_cuda.json'):          # make_figures reads timing_cpu.json
    shutil.copy(f'{t}/timing_cuda.json', f'{t}/timing_cpu.json')
!python experiments/make_figures.py
print(sorted(glob.glob('paper/figures/*')))
""")
code(r"""
!pip -q install pdf2image > /dev/null 2>&1
!apt-get -qq install -y poppler-utils > /dev/null 2>&1
from pdf2image import convert_from_path
from IPython.display import display
for f in ['lstm_curves', 'cifar_curves', 'fidelity', 'regret', 'coef', 'eta']:
    p = f'paper/figures/{f}.pdf'
    if os.path.exists(p):
        print(f); display(convert_from_path(p, dpi=90)[0])
""")
code(r"""
# Tables ka khulasa (train loss = last 3 epochs ka average, acc = best test accuracy)
import json, glob, numpy as np, collections
for task in ['mnist_lstm', 'cifar']:
    runs = collections.defaultdict(list)
    for f in glob.glob(f'results/{task}/*.json'):
        name = os.path.basename(f)[:-5].rsplit('_s', 1)[0]
        h = json.load(open(f))['history']
        runs[name].append((np.mean([r['train_loss'] for r in h[-3:]]), max(r['test_acc'] for r in h)))
    print(f'\n=== {task} ===')
    for k in sorted(runs):
        L, A = np.array(runs[k]).T
        print(f'{k:24s} loss {L.mean():.4f} ± {L.std():.4f}   acc {100*A.mean():.2f}%   ({len(L)} seeds)')
""")

md(r"""
## Step 19 (optional): Paper-scale run, IMDb + ResNet-34 (sirf GPU par)
Original CoBA paper ki settings. Yeh bahut lamba hai (har run ghanton), is liye ek ek optimizer chalayein. `OPT` badal kar dobara chalayein: `AMSGrad`, `Adam`, `CoBA-HZ`, `ACoBA-HZ`, ...
""")
code(r"""
RUN_PAPER_SCALE = False
OPT = 'ACoBA-HZ'
if RUN_PAPER_SCALE:
    if not os.path.exists('data/aclImdb'):
        !wget -q https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -O data/aclImdb.tar.gz
        !tar xzf data/aclImdb.tar.gz -C data
    run_jobs([f'python experiments/train.py --task imdb --imdb_path data/aclImdb --opt {OPT} --lr 1e-2 --epochs 100 --tag _full',
              f'python experiments/train.py --task cifar --arch resnet34 --opt {OPT} --lr 1e-3 --epochs 200 --tag _r34'],
             parallel=1)
""")

md(r"""
## Step 20 (optional): Paper ka PDF compile karna
Agar `paper/` folder mein `.tex` files hain (zip se), to yeh cell LaTeX install kar ke `paper/acoba.pdf` naye results ke saath bana deta hai (~5 minute install).
""")
code(r"""
COMPILE_PAPER = False
if COMPILE_PAPER and os.path.exists('paper/acoba.tex'):
    !apt-get -qq install -y texlive-latex-extra texlive-science latexmk > /dev/null
    !cd paper && latexmk -pdf -interaction=nonstopmode acoba.tex > /dev/null; ls -la acoba.pdf
else:
    print('paper/acoba.tex nahi mila ya COMPILE_PAPER=False. .tex files zip se paper/ folder mein copy karein.')
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
out = os.path.join(os.path.dirname(__file__), "..", "ACoBA_Colab.ipynb")
nbf.write(nb, out)
print("written", out, len(C), "cells")
