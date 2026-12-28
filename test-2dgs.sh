#!/bin/bash
set -e

base_path="/mnt/output/layer_gs/eval_20261128_surfel"

for experiment in "sedan" "spheres" "van" "swab" "toycar"; do

  python train-2dgs.py --config "experiments/surfel/exp_${experiment}_full.yaml" -m "${base_path}/${experiment}"
  python render-2dgs.py -m "${base_path}/${experiment}" --iteration 60000 --refl
  python metrics.py -m "${base_path}/${experiment}"

done
