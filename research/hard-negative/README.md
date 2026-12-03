# ReviewLens · Hard-negative mining

BamiBERT Web v1 was the parent checkpoint for this experiment. The final release uses BamiBERT Specialist. With three independent out-of-fold heads, 141 out of 1,152 original training reviews contained a false positive shared with the released model. A secondary, exploratory review retained 21 examples with textual support for the original annotation. This is a single-reader selection, not independent reannotation. There is one supervised hard decision per review; replay trains on the original ten labels. Confidence values rank candidates and are uncalibrated. False negatives predicted as NONE were outside this experiment.

| Dev Joint Macro-F1 (%) | Seed 42 | Seed 73 | Seed 101 |
|---|---:|---:|---:|
| Original release | 62.27 | 62.27 | 62.27 |
| Random replay, 141 | 62.06 | 62.33 | 61.79 |
| Mined replay, 141 | 62.03 | 62.06 | 61.84 |
| Random replay, 21 | 62.26 | 61.92 | 62.05 |
| Reviewed replay, 21 | 62.36 | 62.09 | 62.13 |

Reviewed replay exceeded its paired control at each seed. The prespecified seed-42 comparison to the parent was +0.09 points (paired review bootstrap 95% interval −1.19 to +1.14). At seed 42 it correctly predicted 91/99 annotated decisions in 77 separately held external product reviews; the parent predicted 92. This partially labeled audit does not measure joint F1. We did not score the new heads on Test. The two replay sizes have different update counts; comparisons within each size isolate the sampling choice. Comparing the two sizes cannot isolate the effect of label review alone.

## Files
The directories hard-negative and hard-reviewed contain matched-control results, per-label precision/recall/F1, seed-42 weights, ONNX head and its fingerprint. Both heads reuse the released encoder. fixed-and-regressed.csv lists original Dev row ID, aspect and reference/predicted labels for improvements and regressions of the reviewed head. mined.csv includes the original Train examples; reviewed.csv explains the retained subset. Each evaluation counts all 30 aspect/polarity pairs.

## Reproduce
Use the ReviewLens_BamiBERT_Study source bundle and its original UIT-ViSFD data. Run its augmentation/run_study.sh in a fresh directory to recreate rows.json and cache/*.f32. Place that working directory at augmentation/ alongside hard-negative/ and hard-reviewed/ from this archive. Place the unpacked original Bami site at site/dist, and the pinned pretrained Bami model.safetensors and tokenizer.json at base/ (revision in run/release.json). Use Python 3.12, Torch 2.6.0, NumPy, ONNX, ONNX Runtime, tokenizers and safetensors. From this working root run:

    (cd run && python cache.py /absolute/path/to/UIT-CSVs)
    cp augmentation/baseline-head.safetensors run/selected.safetensors
    (cd hard-negative && python mine.py && python compare.py)
    cp hard-negative/{oof.npy,folds.npy,reviewed.csv} hard-reviewed/
    (cd hard-reviewed && python ../hard-negative/compare.py --reviewed)

The recovered baseline-head tensor file contains all head.* weights used for continuation. The original run used identical weights from the native checkpoint and asserted every parent Dev decision matched the published output. The mining model never initializes its task head or upper encoder blocks from a UIT-trained checkpoint. All three fold heads use frozen pretrained Bami representations. External reviews are entirely excluded from mining and replay.
