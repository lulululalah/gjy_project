"""Integrate verified scope/Stage-II/development fixes without claiming pending runs."""
from pathlib import Path
import hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;PAPER=ROOT/'paper/manuscript'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
scope=json.loads((OUT/'scope_evaluation/summary.json').read_text());models={m['key']:m for m in scope['models']}
bootstrap=json.loads((OUT/'scope_evaluation/group_bootstrap.json').read_text());intervals={r['model']:r for r in bootstrap['models']}
stage2=json.loads((OUT/'stage2/summary.json').read_text());assert stage2['cosmetic_targets']==812
old1=json.loads((ROOT/'work/jcde_revision_20261213/stage1_baselines/stage1_baselines_summary.json').read_text())
old2=json.loads((ROOT/'work/jcde_revision_20261213/stage2_ablations/stage2a_ablations_summary.json').read_text())
metadata={r['key']:r for r in old1+old2}
main=PAPER/'main.tex';before=main.read_text(encoding='utf-8');text=before
backup=OUT/'manuscript_before';backup.mkdir(exist_ok=True)
for path in [main,PAPER/'manuscript_state.json',PAPER/'figures/current_assets.json',PAPER/'main.pdf']:
    if not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
def paragraph(prefix,replacement):
    global text
    candidates=[p for p in text.split('\n\n') if p.startswith(prefix)]
    assert len(candidates)==1,prefix
    text=text.replace(candidates[0],replacement)
def table(label,replacement):
    global text
    candidates=[p for p in re.findall(r'\\begin\{table\}.*?\\end\{table\}',text,re.S) if '\\label{'+label+'}' in p]
    assert len(candidates)==1,label
    text=text.replace(candidates[0],replacement)

training=next(p for p in text.split('\n\n') if p.startswith('The network is trained from fresh'))
old=next(s for s in re.split(r'(?<=\.) ',training) if s.startswith('All architectural choices'))
replacement=(r'The reference configuration uses $K=4$, a 64D hidden state, a 192D adapter, patch parameters $c=20$ and $B=51$, and loss penalties $\lambda_r=3$, $\lambda_a=2$, and weight cap $5$; raw edge counts and the unique-neighbour-to-edge ratio are excluded. '
 r'The test partition had previously informed diagnosis and method development, so its fixed-split scores are treated as a development benchmark. Controlled comparisons retain the split and use prescribed final-epoch checkpoints while varying the stated components.')
training=training.replace(old,replacement+' ')
paragraph('The network is trained from fresh',training)
metric_line=next(line for line in text.splitlines() if line.startswith('complemented by overall face accuracy'))
text=text.replace(metric_line,
 r'Overall face accuracy is $\mathrm{Acc}=\sum_k TP_k/N$ on the common three-class benchmark. Background, cosmetic-feature and accuracy results use the 25-aircraft benchmark. Rivet test results use a fixed task containing 7,230 target faces; all non-rivet faces in its evaluation graphs are negatives. Every baseline and ablation uses the same evaluation graphs and true labels for each task, with its own training-fitted normalisation. Metrics from different tasks are not averaged into a foreground score. Intervals in Table~\ref{tab:baselines} use 10,000 bootstrap resamples of the 24 airframe groups, keeping related models and their evaluation variants together. These intervals condition on the retained weights and corpus.')

labels=[('all_background','All-background (trivial)'),('rule_area',r'Rule: $r_i^{\mathrm{area}}$ thresholds (tuned)'),('rule_area_fixed1e4',r'Rule: fixed $r_i^{\mathrm{area}}\le10^{-4}$'),
 ('rule_area_surftype_tree',r'Rule: CART ($r_i^{\mathrm{area}}$, surf.\ type)'),('rule_geom_tree',r'Rule: CART (4 geom.\ features)'),
 ('mlp_46d','MLP (46D node-only, 4L)'),('graphsage_4l','GraphSAGE (4L, no edge attrs)'),('gcn_4l','GCN (4L, no edge attrs)'),
 ('aagnet_adapted','AAGNet-adapted (3L, 64D edge)'),('gatv2_4l','GATv2 (4L, 4 heads, no edge)'),('nnconv_frozen','Reference NNConv')]
rows=[]
for key,label in labels:
    m=models[key];ci=intervals[key]['cosmetic_f1_ci95'];params=metadata[key]['params']
    cells=[label,'--' if key.startswith('rule_') and params==0 else f'{params:,}',f"{100*m['accuracy']:.2f}",f"{m['rivet']['f1']:.4f}",
      f"{m['cosmetic']['f1']:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]",f"{m['rivet']['fp']:,}/{m['cosmetic']['fp']:,}"]
    if key=='nnconv_frozen':cells=[r'\textbf{'+c+'}' for c in cells]
    rows.append(' & '.join(cells)+r' \\')
table('tab:baselines',r'''\begin{table}[!ht]
\centering
\singlespacing
\scriptsize
\captionsetup{font=footnotesize,skip=3pt}
\caption{Reference \texttt{NNConv} ($K=4$, 46D+6D) and baseline comparisons. Brackets give airframe-group bootstrap 95\% intervals; FP lists rivet/cosmetic false-positive counts.}\label{tab:baselines}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Method & Params & Acc (\%) & Rivet F1 & Cosmetic F1 [95\% CI] & FP ($r/s$) \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table}''')

rule_best=max(models[k]['rivet']['f1'] for k in models if k.startswith('rule_'))
mlp=models['mlp_46d'];gat=models['gatv2_4l'];ref=models['nnconv_frozen']
contrast=next(c for c in bootstrap['paired_cosmetic_contrasts'] if 'gatv2' in c['contrast'])
enum_start=text.index(r'\begin{enumerate}[label=(\alph*)]',text.index('To contextualise these scores'))
enum_end=text.index(r'\end{enumerate}',enum_start)+len(r'\end{enumerate}')
text=text[:enum_start]+r'''\begin{enumerate}[label=(\alph*)]
  \item \textit{Threshold rules are insufficient for recognition.} All-background prediction scores 92.50\% classification accuracy with zero target F1. Threshold and CART rules attain at most '''+f'{rule_best:.4f}'+r''' rivet F1 and 0.1691 cosmetic F1, with substantially more false positives than the learned models.
  \item \textit{Local message passing improves cosmetic recognition.} The reference \texttt{NNConv} yields cosmetic F1 0.8619 compared with 0.6754 for the node-only 46D MLP. Cosmetic false positives decrease from '''+f"{mlp['cosmetic']['fp']} to {ref['cosmetic']['fp']}"+r'''. The MLP has slightly higher rivet F1 but produces more rivet false positives ('''+f"{mlp['rivet']['fp']} vs.\ {ref['rivet']['fp']}"+r''').
  \item \textit{Edge-conditioned vs.\ attention aggregation.} The reference \texttt{NNConv} achieves higher cosmetic F1 than GCN (0.7768), GraphSAGE (0.6459), and AAGNet-adapted (0.7921). GATv2 achieves cosmetic F1 0.8707 with fewer parameters (47,697 vs.\ 291,143). On the common rivet task, the reference yields F1 0.9399 versus '''+f"{gat['rivet']['f1']:.4f}"+r''' for GATv2, with '''+f"{ref['rivet']['fp']} vs.\ {gat['rivet']['fp']}"+r''' rivet false positives. The paired group-bootstrap interval for the cosmetic F1 difference (\texttt{NNConv} minus GATv2) is '''+f"$[{contrast['ci95'][0]:.3f},\\,{contrast['ci95'][1]:.3f}]$"+r'''.
\end{enumerate}'''+text[enum_end:]

ablation_labels=[('nnconv_frozen','Reference NNConv'),('abl_full_graph','Full-graph (unmatched update budget)'),('abl_k2_layers',r'Depth / hops $K=2$ (2L NNConv)'),('abl_k3_layers',r'Depth / hops $K=3$ (3L NNConv)'),('abl_with_edge_counts','+Raw edge counts (48D node vector)'),('abl_no_edge_attrs','Zero 6D edge attributes'),('abl_no_position',r'Drop position features $(\zeta_i,\rho_i)$ (44D)')]
rows=[]
for key,label in ablation_labels:
    m=models[key];cells=[label,f"{metadata[key]['params']:,}",f"{100*m['accuracy']:.2f}",f"{m['rivet']['f1']:.4f}",f"{m['cosmetic']['precision']:.4f}",f"{m['cosmetic']['recall']:.4f}",f"{m['cosmetic']['f1']:.4f}",f"{m['rivet']['fp']:,}/{m['cosmetic']['fp']:,}"]
    if key=='nnconv_frozen':cells=[r'\textbf{'+c+'}' for c in cells]
    rows.append(' & '.join(cells)+r' \\')
table('tab:ablations',r'''\begin{table}[!ht]
\centering
\singlespacing
\scriptsize
\captionsetup{font=footnotesize,skip=3pt}
\caption{Single-seed representation and training variants of the reference \texttt{NNConv} ($K=4$, 46D+6D).}\label{tab:ablations}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
Variant & Params & Acc (\%) & Rivet F1 & Cos.\ P & Cos.\ R & Cos.\ F1 & FP ($r/s$) \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table}''')
old_ablation=next(p for p in text.split('\n\n') if p.startswith('Table~\\ref{tab:ablations} compares'))
old_ablation=old_ablation.replace('170 background false positives',f"{models['abl_no_edge_attrs']['cosmetic']['fp']} cosmetic false positives").replace('400 optimisation updates','2,000 optimisation updates')
paragraph('Table~\\ref{tab:ablations} compares',old_ablation)
paragraph('In an earlier diagnostic CAD run',
 r'We repeated the Stage-II evaluation on the current rivet-stage outputs. Native STEP correspondence preserved all 812 original cosmetic ground-truth faces across 25,332 intermediate faces; prediction labels were not used to construct this truth. Fresh recognition yields cosmetic F1 0.8596 (649 true positives, 49 false positives and 163 false negatives), compared with 0.8619 for mapped Stage-I predictions. Across the 22 aircraft with rivet-stage geometry changes, the corresponding F1 values are 0.9559 and 0.9585. The scores are close; re-recognition updates the labels on the rebuilt graph without demonstrating an accuracy gain over mapping in this experiment.')

assert main.read_text(encoding='utf-8')==before
main.write_text(text,encoding='utf-8')
state_path=PAPER/'manuscript_state.json';state=json.loads(state_path.read_text(encoding='utf-8'))
state['evidence_completion_20261214']=dict(status='EXPERIMENTS_RUNNING',authority='Author explicitly requested completing the five identified evidence fixes.',
 protocol='../../work/paper_evidence_completion_20261214/protocol.json',
 completed=['common_scope_recomputed_for_all_17_models','current_stage2_recomputed','unsupported_pretest_selection_claim_corrected'],
 remaining=['complete_training_suite','repeated_and_finer_meshing','native_geometry_summary','final_artifact_validation_and_publication'],
 source_tex_sha256=sha(main),pdf_current_for_this_round=False,submission_ready=False)
save(state_path,state)
registry_path=PAPER/'figures/current_assets.json';registry=json.loads(registry_path.read_text(encoding='utf-8'));registry['main_tex_sha256']=sha(main);save(registry_path,registry)
(OUT/'known_candidate.txt').write_text('\n\n'.join(p for p in text.split('\n\n') if p not in set(before.split('\n\n')))+'\n',encoding='utf-8')
save(OUT/'known_revision.json',dict(main_tex_sha256=sha(main),candidate_sha256=sha(OUT/'known_candidate.txt'),reference_metrics_preserved=True,
 changed=['Table4 and5 common rivet scores, paired-class FP and cluster intervals','current Stage-II evidence','training-development disclosure'],
 published=False,training_and_mesh_followups_still_running=True))
print('Verified first three fixes integrated; pending experiments are not claimed as completed.')
