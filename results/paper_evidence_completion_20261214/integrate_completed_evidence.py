"""Integrate only completed, verified follow-up evidence into the active source."""
from pathlib import Path
import hashlib, json, math, re, shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
PAPER = ROOT / 'paper/manuscript'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scientific(value):
    if value == 0:
        return '$0$'
    exponent = math.floor(math.log10(abs(value)))
    return rf'${value / 10 ** exponent:.2f}\times10^{{{exponent}}}$'


def distance(value):
    return scientific(value)[:-1] + r'\,D$'


def main():
    recognition = load(WORK / 'recognition_aggregate.json')
    mesh = load(ROOT / 'results/mesh_followup_20261214/verified_summary.json')
    geometry = load(WORK / 'geometry_aggregate.json')
    assert all(r['status'] == 'COMPLETED' for r in [recognition, mesh, geometry])
    assert len(recognition['runs']) == 10 and all(r['job']['split'] == 'fixed' for r in recognition['runs'].values())
    assert all(r['cosmetic_f1']['n'] == 3 for r in recognition['three_seed'].values())
    scope = {r['key']: r for r in load(WORK / 'scope_evaluation/summary.json')['models']}
    scope.update({r['key']: r for r in load(WORK / 'scope_evaluation_extra/summary.json')['models']})
    source = PAPER / 'main.tex'
    before = source.read_text(encoding='utf-8')
    text = before
    assert '\\label{tab:repeatability}' not in before, 'Already integrated; review subsequent edits separately.'

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, old[:100]
        text = text.replace(old, new)

    def paragraph(prefix, new):
        old = next(p for p in text.split('\n\n') if p.startswith(prefix))
        replace(old, new)

    def table(label, new):
        nonlocal text
        at = text.index('\\label{' + label + '}')
        start = text.rfind('\\begin{table}', 0, at)
        end = text.index('\\end{table}', at) + len('\\end{table}')
        text = text[:start] + new + text[end:]

    replace('using a single airframe-grouped split and fixed random seed 123 (no separate validation partition is carved from the 75 training models; multi-seed and grouped cross-validation variance remain subjects for future work)',
            'using the reference airframe-grouped split and random seed 123; no separate validation partition is carved from the 75 training models')
    replace('Metrics from different tasks are not averaged into a foreground score.', 'Class-specific scores are reported separately for these evaluation tasks.')
    with np.load(WORK / 'scope_evaluation/per_case/nnconv_frozen.npz') as z:
        total_faces = len(z['truth'])
        positive_faces = int((z['truth'] == 1).sum())
    assert positive_faces == 7230
    replace('Rivet test results use a fixed task containing 7,230 target faces; all non-rivet faces in its evaluation graphs are negatives.',
        f'Rivet test results use a fixed set of labelled geometry variants within the held-out airframe groups, containing {total_faces:,} faces: 7,230 rivet targets and {total_faces-positive_faces:,} non-rivet negatives.')
    replace('raw edge-segment counts are excluded from all inputs.', 'raw edge-segment counts are excluded from the reference model inputs.')
    replace(r'The reference \texttt{NNConv} classifier achieves F1 scores of 0.9399 for rivets and 0.8619 for cosmetic features;',
            r'On the fixed development benchmark, the reference \texttt{NNConv} classifier achieves F1 scores of 0.9399 for rivets and 0.8619 for cosmetic features;')
    replace('The model outperforms geometric rules and an MLP using the same node attributes on cosmetic-feature recognition.',
            'On this benchmark, the model outperforms geometric rules and an MLP using the same node attributes on cosmetic-feature recognition.')
    replace('together with an end-to-end meshing evaluation across 22 complete Gmsh pairs',
            'together with a paired surface-meshing evaluation across 22 complete Gmsh pairs')
    replace('The scores are close; re-recognition updates the labels on the rebuilt graph without demonstrating an accuracy gain over mapping in this experiment.',
            'The two scores are close. Re-recognition assigns labels using the rebuilt graph.')
    methods = r'''Additional experiments assess sensitivity to the training recipe. The full-graph control uses the same initial weights, architecture, loss, optimiser and learning-rate sequence as the reference, with 200 epochs and 54 non-empty batches per epoch. Each training aircraft appears once per epoch: this matches both the 10,800 updates and the 53,439 supervised faces per epoch of local training. Whole-aircraft batches are balanced by face count without using label values. Batch composition, repeated halo computations and floating-point work remain different. Three further controls separately remove the class weights, the background-to-rivet penalty and the area-calibrated cosmetic penalty.

To assess repeatability, we trained \texttt{NNConv}, GATv2 and the node-only MLP on the same aircraft split with seeds 123, 456 and 789. We retained the original runs for seed 123. Local training uses effective batches of up to 51 patches. Each micro-batch contains at most eight patches for \texttt{NNConv} and 51 for GATv2 and the MLP. Gradients are weighted by the number of supervised faces. Full-graph training accumulates gradients one aircraft at a time. All CAD and mesh experiments use the reference checkpoint.'''
    anchor = 'Evaluation uses the fixed final epoch 200 without selecting checkpoints from test scores. Training and inference share the identical 46-dimensional node-attribute and six-dimensional edge-attribute schema (Table~\\ref{tab:node_attribute_groups}) and training-fitted Z-score statistics.'
    replace(anchor, anchor + '\n\n' + methods)

    full = scope['full_graph_update_matched']
    losses = [scope[key] for key in ['no_class_weights', 'no_rivet_penalty', 'no_area_penalty']]
    paragraph('Table~\\ref{tab:ablations} compares',
        rf'''Table~\ref{{tab:ablations}} compares representation, training and loss variants with the reference \texttt{{NNConv}} classifier. The budget-matched full-graph control yields cosmetic F1 {full['cosmetic']['f1']:.4f}, compared with 0.8619 for local training. Both use 200 epochs, 10,800 updates and identical supervised-face exposure, while their batch composition differs. Removing class weights yields cosmetic F1 {losses[0]['cosmetic']['f1']:.4f}. Removing the rivet penalty yields rivet F1 {losses[1]['rivet']['f1']:.4f} with {losses[1]['rivet']['fp']:,} false positives; removing the area penalty yields cosmetic F1 {losses[2]['cosmetic']['f1']:.4f} with {losses[2]['cosmetic']['fp']:,} false positives. Zeroing boundary descriptors yields cosmetic F1 0.8029; the $K=2$, $K=3$, raw-count and position-removal variants yield 0.8143, 0.8556, 0.8416 and 0.8594, respectively. These comparisons use seed 123. Section~\ref{{sec:followup_sensitivity}} reports variation across random seeds.''')
    variants = [
        ('nnconv_frozen', r'\textbf{Reference NNConv}', 291143),
        ('full_graph_update_matched', 'Full graph (matched budget)', 291143),
        ('abl_k2_layers', r'Depth / hops $K=2$ (2L NNConv)', 143079),
        ('abl_k3_layers', r'Depth / hops $K=3$ (3L NNConv)', 217111),
        ('abl_with_edge_counts', '+Raw edge counts (48D)', 293641),
        ('abl_no_edge_attrs', 'Zero 6D edge attributes', 291143),
        ('abl_no_position', r'Drop $(\zeta_i,\rho_i)$ (44D)', 288653),
        ('no_class_weights', 'Uniform class weights', 291143),
        ('no_rivet_penalty', r'Rivet penalty $\lambda_r=0$', 291143),
        ('no_area_penalty', r'Area penalty $\lambda_a=0$', 291143)]
    rows = []
    for key, label, params in variants:
        r = scope[key]; c = r['cosmetic']
        values = [f'{params:,}', f"{100*r['accuracy']:.2f}", f"{r['rivet']['f1']:.4f}",
                  f"{c['precision']:.4f}", f"{c['recall']:.4f}", f"{c['f1']:.4f}", f"{r['rivet']['fp']:,}/{c['fp']:,}"]
        if key == 'nnconv_frozen':
            values = [r'\textbf{' + v + '}' for v in values]
        rows.append(' & '.join([label] + values) + r' \\')
    table('tab:ablations', r'''\begin{table}[!ht]
\centering
\singlespacing
\scriptsize
\captionsetup{font=footnotesize,skip=3pt}
\caption{Representation, training and loss variants of the reference \texttt{NNConv} ($K=4$, 46D+6D), all using seed 123.}\label{tab:ablations}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
Variant & Params & Acc (\%) & Rivet F1 & Cos.\ P & Cos.\ R & Cos.\ F1 & FP ($r/s$) \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular*}
\end{table}''')

    mesh_methods = r'''The follow-up mesh experiment fixes the 22 previously complete pairs before collecting new timings. Each endpoint is meshed in a fresh worker three times at $h_{\max}=D/45$, with serial execution, one Gmsh thread and counterbalanced original/simplified order. Training and geometric-distance jobs finish before timing begins; unrelated desktop load is observed rather than controlled. The primary time is the median of the three generation times for each endpoint. Import, CAD editing and validation are excluded. First-trial mesh counts and quality are reported, with all repeat counts retained for consistency checks. A further pair uses $h_{\max}=D/65$, $h_{\min}=D/6500$ and local size $0.4D/65$, leaving all other controls and original spatial bands fixed. Fine-mesh timing has one trial and is exploratory. Failures retain the 180~s worker limit and are reported without retuning controls.

An independent geometric-distance screen compares each original and final CAD boundary. Native face surfaces are sampled on a trimmed $5\times5$ UV grid at fractions $0.15,0.325,0.5,0.675,0.85$ of each parameter range; a nested $3\times3$ grid tests sampling sensitivity. Native vertices provide fallback samples when no grid point lies inside a trimmed face. Distances use trim-checked native surface projections, bounded UV refinement and native boundary extrema, with conservative bounding-box pruning in both directions. Each sample also undergoes a zero self-distance check within $\max(10^{-8}D,10^{-7})$ in model units. Distances are normalised by the original bounding-box diagonal $D$. Near-feature zones are unions of balls centred on original annotated faces with radius $\max(2\sqrt{A/\pi},0.005D)$; their complement provides a spatial background check. Sample quantiles are not area-weighted surface quantiles. This finite sampling does not certify a continuous Hausdorff bound or aerodynamic fidelity.'''
    anchor = next(p for p in text.split('\n\n') if p.startswith('For downstream discretisation evaluation,'))
    replace(anchor, anchor + '\n\n' + mesh_methods)

    medium = mesh['levels']['medium']; q = medium['quantities']; M = medium['complete_pairs']
    paragraph('The revised mesh comparison covers',
        rf'''The initial mesh experiment attempted all 25 test models. Three models, accounting for 68.31\% of test faces, lacked complete pairs: Convair F-102A and Legacy aircraft~1 exceeded the worker time limit, and A-10 failed closed-loop recovery. These failures remain in the completion totals. The follow-up collected three fresh medium-resolution trials per endpoint on the fixed cohort of 22 previously complete pairs; {M} pairs completed every repeat. For a quantity $q_m$, paired percentage change is $100(q_m^{{\mathrm{{simp}}}}-q_m^{{\mathrm{{orig}}}})/q_m^{{\mathrm{{orig}}}}$. Reported percentage means average the per-model changes. For inference, raw paired differences are averaged within each of the {medium['airframe_groups']} airframe groups. Exact two-sided signed-rank tests use these group means, omit exact zeros and assign midranks to ties.''')
    paragraph('Table~\\ref{tab:e3_mesh} summarises',
        rf'''Table~\ref{{tab:e3_mesh}} summarises the fresh medium-resolution pairs. Mean per-model reductions are {q['cad_faces']['reduction_percent']['mean']:.2f}\% in CAD faces, {q['nodes']['reduction_percent']['mean']:.2f}\% in mesh nodes and {q['triangle_count']['reduction_percent']['mean']:.2f}\% in surface triangles. The mean change in per-endpoint median meshing time is {-q['median_mesh_seconds']['reduction_percent']['mean']:+.2f}\%, with individual changes from {-q['median_mesh_seconds']['reduction_percent']['maximum']:+.2f}\% to {-q['median_mesh_seconds']['reduction_percent']['minimum']:+.2f}\%. The mean fifth-percentile minimum triangle angle changes from {q['angle_p05']['original']['mean']:.2f}$^\circ$ to {q['angle_p05']['simplified']['mean']:.2f}$^\circ$. These measurements describe surface discretisation under the fixed controls.''')
    paragraph('Table~\\ref{tab:processing_summary} reports completion',
        rf'''Table~\ref{{tab:processing_summary}} retains the CAD and initial mesh completion totals. The repeat experiment adds {mesh['attempted_workers']} fresh worker attempts at two resolutions, with {len(mesh['failures'])} failures; all outcomes are retained. Finer-resolution sensitivity is reported in Section~\ref{{sec:followup_sensitivity}}.''')
    table_rows = []
    for name, field, decimals, angle in [('CAD faces','cad_faces',1,False), ('Mesh nodes','nodes',1,False), ('Surface triangles','triangle_count',1,False), ('Meshing time (s, 3-run median)','median_mesh_seconds',2,False), (r'Min angle $p_{05}$ ($^\circ$)','angle_p05',2,True)]:
        v = q[field]
        if angle:
            delta = v['paired_change']; unit = r'^\circ'; sign = 1
        else:
            delta = v['reduction_percent']; unit = r'\%'; sign = -1
        change = sign * delta['mean']
        lo, hi = sorted([sign * delta['minimum'], sign * delta['maximum']])
        pvalue = '--' if field in ['cad_faces','nodes'] else scientific(v['group_signed_rank']['p_two_sided'])
        table_rows.append(f"{name} & {v['original']['mean']:,.{decimals}f} & {v['simplified']['mean']:,.{decimals}f} & ${change:+.2f}{unit}$ & $[{lo:+.2f}{unit},{hi:+.2f}{unit}]$ & {pvalue}" + r' \\')
    table('tab:e3_mesh', rf'''\begin{{table}}[H]
\centering
\singlespacing
\footnotesize
\captionsetup{{font=footnotesize,skip=3pt}}
\caption{{Fresh paired surface-mesh results on {M} complete medium-resolution pairs. Times are per-endpoint medians of three trials. Percentage changes are averaged per model; angle changes are in degrees. Exact tests use mean raw differences within {medium['airframe_groups']} airframe groups.}}\label{{tab:e3_mesh}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrrrr@{{}}}}
\toprule
Quantity ($M={M}$) & \shortstack{{Orig.\\mean}} & \shortstack{{Simp.\\mean}} & \shortstack{{Mean\\change}} & \shortstack{{Change\\range}} & \shortstack{{Exact\\$p$}} \\
\midrule
''' + '\n'.join(table_rows) + r'''
\bottomrule
\end{tabular*}
\end{table}''')

    def mean_sd(value):
        return rf"${value['mean']:.4f}\pm{value['sample_sd']:.4f}$"
    robustness_rows = []
    for model, label in [('nnconv','NNConv'),('gatv2','GATv2'),('mlp','MLP')]:
        seed = recognition['three_seed'][model]
        robustness_rows.append(' & '.join([label, mean_sd(seed['common_rivet_f1']), mean_sd(seed['cosmetic_f1'])]) + r' \\')
    rv = recognition['three_seed']['nnconv']['cosmetic_f1']
    additions = rf'''\subsection{{Sensitivity and repeatability}}\label{{sec:followup_sensitivity}}

\subsubsection{{Variation across random seeds}}

Table~\ref{{tab:repeatability}} shows how recognition varied across random seeds on the same aircraft split. Cosmetic F1 for \texttt{{NNConv}} ranged from {rv['minimum']:.4f} to {rv['maximum']:.4f}. Its mean of {rv['mean']:.4f} exceeded that of the node-only MLP ({recognition['three_seed']['mlp']['cosmetic_f1']['mean']:.4f}). GATv2 had the highest mean ({recognition['three_seed']['gatv2']['cosmetic_f1']['mean']:.4f}) and the smallest standard deviation. These comparisons measure sensitivity to training randomness on the reference split. Performance on other airframe partitions remains uncertain.

\begin{{table}}[!ht]
\centering
\singlespacing
\scriptsize
\captionsetup{{font=footnotesize,skip=3pt}}
\caption{{Face-level F1 on the reference split, reported as the mean $\pm$ sample standard deviation across seeds 123, 456 and 789.}}\label{{tab:repeatability}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrr@{{}}}}
\toprule
Method & Rivet F1 & Cosmetic F1 \\
\midrule
''' + '\n'.join(robustness_rows) + r'''
\bottomrule
\end{tabular*}
\end{table}

\subsubsection{Mesh refinement and sampled geometric deviation}

'''
    common = mesh['refinement_common_ids']
    additions += rf'''Table~\ref{{tab:mesh_refinement}} compares mesh changes at $D/45$ and $D/65$ on the same {len(common)} models that complete both resolutions. The fine experiment completes {mesh['levels']['fine']['complete_pairs']} of the 22 prespecified pairs; all worker outcomes are retained. These results test sensitivity of discretisation changes to the chosen size controls. They do not constitute a volume-mesh or flow-solution assessment.

\begin{{table}}[!ht]
\centering
\singlespacing
\footnotesize
\captionsetup{{font=footnotesize,skip=3pt}}
\caption{{Resolution sensitivity on the {len(common)} common complete pairs. Entries are mean per-model changes from original to simplified geometry. Fine timing is excluded because it has only one trial.}}\label{{tab:mesh_refinement}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrr@{{}}}}
\toprule
Maximum size & Mesh nodes (\%) & Surface triangles (\%) & Min angle $p_{{05}}$ ($^\circ$) \\
\midrule
'''
    for level, denominator in [('medium',45),('fine',65)]:
        r = mesh['refinement_common_cohort'][level]
        additions += rf"$D/{denominator}$ & {-r['nodes']['reduction_percent']['mean']:+.2f} & {-r['triangle_count']['reduction_percent']['mean']:+.2f} & {r['angle_p05']['paired_change']['mean']:+.2f}" + r' \\' + '\n'
    additions += r'''\bottomrule
\end{tabular*}
\end{table}

'''
    g = geometry['changed_pair_maximum_over_D']; inc = geometry['maximum_grid_increment_over_D']
    additions += rf'''The native-boundary screen covers all 25 original/final CAD pairs, including {len(geometry['exact_identity_cases'])} pairs with exactly identical STEP DATA sections. On the changed pairs, the median bidirectional sampled maximum is {distance(g['median'])}, and the largest is {distance(g['maximum'])}. Moving from the nested $3\times3$ grid to the $5\times5$ grid increases the largest per-model sampled maximum by at most {distance(inc['maximum'])}. In total, {geometry['total_sample_points']:,} points represent {geometry['sampled_face_occurrences']:,} of {geometry['total_face_occurrences']:,} face occurrences across the two endpoints; vertex fallback is used on {geometry['fallback_face_directions']:,} face occurrences. The maximum sampled self-distance is {distance(geometry['maximum_self_distance_over_D'])}. The largest sampled distance outside the annotated-feature zones is {distance(geometry['largest_far_background_sample_distance_over_D'])}. These observations describe sampled geometric changes; they do not bound unsampled locations or establish aerodynamic equivalence.

'''
    replace('\\section{Conclusions}\\label{sec:conclusions}', additions + '\\FloatBarrier\n\n\\section{Conclusions}\\label{sec:conclusions}')
    paragraph('The current evidence comes from a single grouped split.',
        'Repeated training showed that cosmetic recognition varied with the random seed on the fixed aircraft split. Further work will test transfer to independent aircraft sources and assess geometric fidelity and aerodynamic consequences at higher spatial resolution.')
    if q['median_mesh_seconds']['reduction_percent']['mean'] > 0:
        replace('The existing paired Gmsh experiment showed lower mean surface triangle counts and shorter mean mesh generation times under identical controls.',
                'Repeated paired Gmsh measurements showed lower mean surface triangle counts and shorter mean mesh generation times under identical controls.')
    else:
        replace('The existing paired Gmsh experiment showed lower mean surface triangle counts and shorter mean mesh generation times under identical controls.',
                'Paired Gmsh measurements showed lower mean surface triangle counts under identical controls, while repeated timings quantified the computational effect.')
        replace('paired Gmsh comparisons show lower mean surface triangle counts and shorter mean mesh generation times after simplification.',
                'paired Gmsh comparisons show lower mean surface triangle counts after simplification, while repeated timings assess the change in mesh generation cost.')
    snapshot = WORK / 'main_before_completed_integration.tex'
    assert not snapshot.exists()
    shutil.copy2(source, snapshot)
    source.write_text(text, encoding='utf-8')
    registry_path = PAPER / 'figures/current_assets.json'
    registry = load(registry_path); registry['main_tex_sha256'] = sha(source)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    save = dict(status='SOURCE_INTEGRATED_PDF_PENDING', main_tex_sha256=sha(source),
        recognition_sha256=sha(WORK / 'recognition_aggregate.json'),
        mesh_sha256=sha(ROOT / 'results/mesh_followup_20261214/verified_summary.json'),
        geometry_sha256=sha(WORK / 'geometry_aggregate.json'))
    (WORK / 'integration.json').write_text(json.dumps(save, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(save, indent=2))


if __name__ == '__main__':
    main()
