# Paired Gmsh surface meshes from revised CAD outputs

All 25 original/revised CAD pairs were attempted afresh with Gmsh 4.15.2. 22 pairs completed; 3 pairs were incomplete. 44 native meshes were generated and reopened for verification.

The simplified inputs come from results/cad_scope_safe_20261213/cad/summary.json (raw-three-class-cad-v8-rivet-step-validated). Original inputs, model weights, and CAD inputs were not modified.

Controls: identical within each pair; original-derived maximum size D/45, local size 0.4 of maximum, transition width 0.08D, curvature 16, Delaunay surface algorithm, first-order triangles, one Gmsh thread. One fresh run per variant; 180 s total worker time limit including import, meshing and measurement. Original-derived size-control files were reused only after source hashes and recomputed controls agreed.

summary.json records all completion outcomes and verified-file hashes. per_model.csv records all 25 cases. meshes/ contains native .msh files, actual triangle arrays (.npz), worker JSON and logs.

Table 7 uses this new completion audit. Historical Table 6 size/quality/timing statistics and existing qualitative figures remain tied to results/gmsh_surface_25_20261212 and are not replaced by these single-pass results.

Timeout pair IDs: 019, 079
Failure pair IDs: 082
