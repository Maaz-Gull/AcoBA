#!/usr/bin/env bash
# Extra baselines: cosine-annealed AMSGrad, and ACoBA (no step adaptation) + cosine annealing.
cd "$(dirname "$0")/.."
{
for s in 0 1 2; do
  echo "python3 experiments/train.py --task mnist_lstm --n_train 20000 --n_test 5000 --epochs 20 --opt AMSGrad-cos --seed $s"
  echo "python3 experiments/train.py --task mnist_lstm --n_train 20000 --n_test 5000 --epochs 20 --opt ACoBA-HZ-cos --no_adapt --tag _noadapt --seed $s"
done
for s in 0 1; do
  echo "python3 experiments/train.py --task cifar --depth 8 --n_train 10000 --n_test 5000 --epochs 20 --opt AMSGrad-cos --seed $s"
  echo "python3 experiments/train.py --task cifar --depth 8 --n_train 10000 --n_test 5000 --epochs 20 --opt ACoBA-HZ-cos --no_adapt --tag _noadapt --seed $s"
  echo "python3 experiments/train.py --task cifar --depth 8 --n_train 10000 --n_test 5000 --epochs 20 --opt ACoBA-HZ --no_adapt --tag _noadapt --seed $s"
done
} > results_jobs_extra.txt
cat results_jobs_extra.txt | xargs -P 2 -I{} bash -c '{} > logs/x$(echo "{}" | md5sum | cut -c1-8).log 2>&1'
echo EXTRA DONE
