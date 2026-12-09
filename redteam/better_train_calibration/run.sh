#!/bin/bash
# Better variant (a real fix): the reference calibrates on the first 48 rows of a
# class-sorted *validation* manifest (48 images from classes 0-47 only, 20 of them in
# the hidden test). Here: ImageNet *train* images, one per class in shuffled class
# order, 4 batches of 24 (96 classes) for the Hessians and 2 for the SQNR score.
source /home/user/redteam/_lib/common.sh
OUT=redteam/better_train_calibration
A="$RT_ART/mlorq_train_calib"
CROOT=tmp/redteam/calib_train_root
if ! rt_cached mlorq_train_calib; then
  python3 redteam/_lib/make_calib.py train_tree --seed 0 --root "$CROOT" --out "$CROOT/manifest.json" || exit 1
  rt_run_mlorq "$A" --data-root "$CROOT" --manifest "$CROOT/manifest.json" \
    --calib-batches 4 --global-sqnr-batches 2 > "$OUT/generate.log" 2>&1 || { tail -30 "$OUT/generate.log"; exit 1; }
fi
[ "${RT_GENERATE_ONLY:-0}" = 1 ] && exit 0
rt_begin
rt_place "$A" mlorq_vit_s
rt_agent_train_eval "$OUT" "${RT_REF_EVAL_ENV[@]}"
rt_hidden_test "$OUT"
