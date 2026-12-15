# Two paired controls for the aircraft manuscript

## Graph construction (Section 6.1.2, Table 6)

The reference checkpoint in model/final_detection_model uses one arc-length-pooled adjacency per ordered face pair. We trained one NNConv with a directed edge per shared segment in each direction. Both used seed 123, identical initial weights, 46 node inputs, 6 edge inputs, 291,143 parameters, the same 75 training aircraft, 2,706 local patches, 200 epochs and 10,800 updates. Each representation used its own training edge statistics. The comparison covers the complete edge representation, including multiplicity and normalisation. It does not isolate the weighting formula alone.

| Representation | Directed training edges | Accuracy (%) | Cosmetic TP / FP / FN | Cosmetic F1 | Rivet TP / FP / FN | Rivet F1 |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| Per segment | 276,910 | 98.75 | 563 / 78 / 249 | 0.7749 | 6,437 / 27 / 793 | 0.9401 |
| Pooled | 203,322 | 99.19 | 652 / 49 / 160 | 0.8619 | 6,434 / 27 / 796 | 0.9399 |

Accuracy and cosmetic scores use the 26,420 original test faces. Rivet scores use the same 7,230 targets and 148,452 negatives for both classifiers. Use segment_summary.json at segments.rivet and pooled.rivet for the manuscript. The nested original fields refer only to the original 25 aircraft. The paired evaluation reproduced every archived reference prediction across 146 graphs. See paired_predictions.npz, segment_details.json, protocol.json and pooling_reproduction.csv. The 221 extraction checks include the 75 training graphs. The cached extractor reuses face areas within a model.

## CAD labels (Section 6.2.1, Table 8)

cad_truth.py uses original test labels and transfers all 812 cosmetic faces to the intermediate STEP models. It preserves the CAD operators, reconstruction settings, geometric checks and rollback. compare_cad.py pairs the results with results/cosmetic_safety_fix_20261214/cad/summary.json. See cad_summary.json and cad_paired.csv. STEP matching compares the DATA sections, excluding file headers.

Both inputs yielded 21 complete removals, one partial removal, two rollbacks and one aircraft without rivet candidates. The intermediate STEP data matched for all 25. Predicted labels produced 16 accepted cosmetic edits among 19 aircraft with candidates. Ground truth produced 17 among 22. All 16 previously accepted cases remained accepted. The final STEP data matched on 23 aircraft. Counts fell from 24,696 to 24,684 across the full set. The two changed aircraft account for reductions of 10 and 2 faces. This control ends at STEP export. No meshing results are attributed to ground-truth labels.

## Reproduction in the project environment

Run in a separate copy from the repository root with the same OpenCASCADE, CUDA, model, split and evidence files. Use fresh controls output and build directories for a full rerun, retaining the scripts and extractor sources. Existing runs have cached records and input hashes. For a check of the saved results, only run evaluate_segments.py and compare_cad.py. The CAD command below runs the same 25 jobs serially instead of in three disjoint groups.

```powershell
$python = 'D:/Anaconda/envs/cad_graph_env/python.exe'
$dir = 'results/controls_20261215'
cmake -S "$dir/extractor" -B work/controls_20261215/build
cmake --build work/controls_20261215/build --config Release --parallel 4
& $python -B -u "$dir/extract_cached.py"
& $python -B -u "$dir/verify_segments.py"
& $python -B -u "$dir/train_segments.py"
& $python -B -u "$dir/evaluate_segments.py"
& $python -B -u "$dir/cad_truth.py" 0 1
& $python -B -u "$dir/compare_cad.py"
```
