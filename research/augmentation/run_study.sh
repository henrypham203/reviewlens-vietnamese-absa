#!/usr/bin/env bash
set -eu
# Run inside a fresh working directory containing the files in research/augmentation.
# data_dir contains the original Train.csv, Dev.csv and Test.csv.
data_dir=$(realpath "${1:?path to UIT-ViSFD CSVs}")
assets_dir=$(realpath "${2:?path to local-web/assets}")
python -m pip install 'torch==2.6.0' numpy safetensors 'onnx==1.17.0'
npm install --no-save onnxruntime-web@1.20.1
runtime_dir="$(pwd)/node_modules/onnxruntime-web/dist"
python recover_release.py "$assets_dir/bami"
python prepare.py "$data_dir" "$assets_dir/bami/release.json"
mkdir -p external
source_root='https://huggingface.co/datasets/Naut1507/Vietnamese-product-reviewss/resolve/fe1b7a4a4e33950948ae10b722a3b36ea7524fc8'
curl -fLsS "$source_root/raw/tgdd_phone_reviews_raw.csv" -o external/tgdd_phone_reviews_raw.csv
curl -fLsS "$source_root/processed/Dataset_ASC_final.csv" -o external/Dataset_ASC_final.csv
sha256sum -c external-inputs.sha256
python external_data.py "$data_dir" "$assets_dir/bami/release.json"
pids=()
for shard in 0 1 2 3; do
  node encode.cjs "$runtime_dir" "$assets_dir/bami" encoder.onnx "$shard" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python experiment.py baseline-head.safetensors "parent-dev-web.json"
python external_study.py baseline-head.safetensors
python export_head.py ext-combined-seed42.safetensors export "$assets_dir/bami/release.json"
node verify_web.cjs "$runtime_dir" export/adapted-head-*.onnx web-dev-pred.json
