#!/bin/bash
# Review rerun, two copies of the final code on one GPU each (ImageNet bound read-only), calibration seed 3.
cd /home/user
# copy 1
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
python -m method.run_mlorq --out-root checkpoints --variants mlorq --seed 3 --suffix _vs3
# review probe: MLoRQ with a one-image, one-iteration label-free Hessian
python -m method.run_mlorq --out-root checkpoints --variants mlorq --seed 3 --hessian-images 1 --hessian-iters 1 --suffix _vprobe_hess1_s3
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# copy 2
python -m method.run_mlorq --out-root checkpoints --variants mp_only,near_uniform_adaround --seed 3 --suffix _vs3
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vablations_test.json
