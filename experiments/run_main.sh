#!/usr/bin/env bash
# STEP 7 -- full (CPU-scaled) experiment grid. Runs 2 jobs in parallel (1 thread each).
# On a GPU, drop --n_train/--n_test, use --arch resnet34 and --task imdb for the paper's setting.
cd "$(dirname "$0")/.."
OPTS="AdaGrad RMSProp Adam AMSGrad CoBA-HZ CoBA-HS CoBA-FR CoBA-PRP CoBA-DY ACoBA-HZ ACoBA-HS ACoBA-FR ACoBA-PRP ACoBA-DY"
{
for s in 0 1 2; do for o in $OPTS; do
  echo "python3 experiments/train.py --task mnist_lstm --n_train 20000 --n_test 5000 --epochs 20 --opt $o --seed $s"
done; done
for s in 0 1 2; do
  B="python3 experiments/train.py --task mnist_lstm --n_train 20000 --n_test 5000 --epochs 20 --opt ACoBA-HZ --seed $s"
  echo "$B --no_smooth --tag _nosmooth"; echo "$B --no_adapt --tag _noadapt"
  echo "$B --no_clip --tag _noclip";     echo "$B --second_moment g --tag _vg"
done
for s in 0 1; do for o in $OPTS; do
  echo "python3 experiments/train.py --task cifar --depth 8 --n_train 10000 --n_test 5000 --epochs 20 --opt $o --seed $s"
done; done
} > results_jobs.txt
mkdir -p logs
cat results_jobs.txt | xargs -P 2 -I{} bash -c '{} > logs/$(echo "{}" | md5sum | cut -c1-8).log 2>&1'
echo ALL DONE
