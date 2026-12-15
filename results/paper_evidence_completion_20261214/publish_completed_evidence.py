"""Publish only the exact PDF and evidence that received the final review."""
from pathlib import Path
import hashlib, json, os, shutil, time
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
PAPER = ROOT / 'paper/manuscript'
ARCHIVE = ROOT / 'results/paper_evidence_completion_20261214'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    built = load(WORK / 'build_review.json')
    review = load(WORK / 'delivery_review.json')
    assert review['main_tex_sha256'] == built['main_tex_sha256'] == sha(PAPER / 'main.tex')
    assert review['pdf_sha256'] == built['pdf_sha256'] == sha(WORK / 'latex/main.pdf')
    assert review['candidate_sha256'] == built['candidate_sha256'] == sha(WORK / 'candidate.txt')
    required = ['argument_structure', 'source_evidence_alignment', 'scope_and_denominators',
                'exact_candidate_prose', 'citation_changes', 'tables_and_references', 'figure_provenance',
                'all_pages_visual', 'no_unresolved_scope_blocker']
    assert all(review['checks'][name] is True for name in required)
    assert sorted(review['visual_reviewed_pages']) == list(range(1, built['pages'] + 1))
    assert len(review['audit_dispositions']) == len(load(WORK / 'candidate_audit.json')['findings'])
    assert load(ARCHIVE / 'archive_index.json')['status'] == 'EVIDENCE_ARCHIVED'
    recognition = load(ARCHIVE / 'recognition_aggregate.json')
    geometry = load(ARCHIVE / 'geometry_aggregate.json')
    mesh = load(ROOT / 'results/mesh_followup_20261214/verified_summary.json')
    assert all(r['status'] == 'COMPLETED' for r in [recognition, geometry, mesh])
    assert len(recognition['runs']) == 10 and all(r['job']['split'] == 'fixed' for r in recognition['runs'].values())
    assert load(ARCHIVE / 'scope_evaluation/exact_reproduction_audit.json')['status'] == 'PASS'
    assert load(ARCHIVE / 'geometry_index_spotcheck.json')['status'] == 'PASSED'
    for path, digest in load(WORK / 'protocol.json')['inputs'].items():
        assert sha(ROOT / path) == digest, path
    baseline_pointer = load(ROOT / 'results/current_model/mesh_latest.json')
    cad_pointer = load(ROOT / 'results/current_model/cad_latest.json')
    assert sha(ROOT / cad_pointer['summary']) == load(ROOT / 'results/mesh_followup_20261214/protocol.json')['cad_summary_sha256']
    assert all(r['arrays_identical'] for r in mesh['frozen_figure_comparison']), 'Update affected figure meshes before publication.'
    pdf = WORK / 'latex/main.pdf'
    assert len(PdfReader(pdf).pages) == built['pages']
    backup = WORK / 'before_publish'; backup.mkdir(exist_ok=True)
    for path in [PAPER / 'main.pdf', PAPER / 'manuscript_state.json', ROOT / 'results/current_model/mesh_latest.json', ROOT / 'results/current_model/README.md']:
        target = backup / path.name
        if not target.exists():
            shutil.copy2(path, target)
    staged = PAPER / 'main.pdf.evidence-updating'
    shutil.copy2(pdf, staged)
    for attempt in range(10):
        try:
            os.replace(staged, PAPER / 'main.pdf')
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.3)
    assert sha(pdf) == sha(PAPER / 'main.pdf')
    baseline_pointer['followup'] = dict(protocol_id='cad-v9-mesh-repeat-and-refinement-20261214',
        verified_summary='results/mesh_followup_20261214/verified_summary.json',
        verified_summary_sha256=sha(ROOT / 'results/mesh_followup_20261214/verified_summary.json'),
        medium_trials_per_endpoint=3, medium_complete_pairs=mesh['levels']['medium']['complete_pairs'],
        fine_complete_pairs=mesh['levels']['fine']['complete_pairs'],
        manuscript_policy='Table 6 uses fresh medium-trial counts/quality and per-endpoint three-trial median times. Table 7 retains initial25-model completion. Refinement uses common complete pairs. Existing figure arrays are exactly reproduced by fresh medium meshes.')
    save(ROOT / 'results/current_model/mesh_latest.json', baseline_pointer)
    readme = ROOT / 'results/current_model/README.md'
    readme.write_text('''# 当前模型与实验记录

当前 CAD 输出以 `cad_latest.json` 指向的 CAD-v9 记录为准；几何安全修复复核了全部 25 个测试输出。

`mesh_latest.json` 的主记录保留全部 25 个模型的初始网格完成情况；`followup` 指向三次新计时、较细网格及原生文件核验的补充结果。论文 Table 6 使用新试验的网格统计和每个端点三次时间的中位数，Table 7 保留初始完成情况。现有图像使用当前 CAD-v9；其中展示的中等密度网格数组与新试验一致，图像来源和数值已复核。

`results/paper_evidence_completion_20261214` 保存共同铆钉评估、当前中间 CAD 的第二阶段识别、训练预算和损失消融、固定划分下的三随机种子结果，以及几何采样偏差报告和来源哈希。参考 NNConv 权重不变；补充模型未用于选择 CAD 输出。

历史 CAD-v8、2026-12-12 和早期 OCC 网格记录保留为历史证据。网格生成计时不包含 CAD 编辑或完整准备过程。原生几何距离来自有限采样，不代表连续曲面的误差上界或 CFD 保真度验收。
''', encoding='utf-8')
    state_path = PAPER / 'manuscript_state.json'; state = load(state_path)
    state['project']['active_release'] = 'manuscript-evidence-completion-20261214'
    state['evidence_completion_20261214'].update(remaining=[], source_tex_sha256=sha(PAPER / 'main.tex'),
        scope_amendment='../../results/paper_evidence_completion_20261214/scope_amendment.json',
        completed=['common_rivet_evaluation', 'stage2_current_cad', 'development_disclosure',
                   'matched_budget_and_loss_ablations', 'three_seeds_fixed_split', 'repeated_and_finer_meshing',
                   'native_geometry_sampling', 'updated_pdf_review'])
    state['evidence_completion_20261214'].update(status='COMPLETED_AND_REVIEWED', experiments_complete=True,
        main_tex_sha256=sha(PAPER / 'main.tex'), pdf_sha256=sha(pdf), pdf_pages=built['pages'],
        published=True, pdf_current_for_this_round=True, submission_ready=False,
        evidence_archive='../../results/paper_evidence_completion_20261214',
        recognition_summary='../../results/paper_evidence_completion_20261214/recognition_aggregate.json',
        geometry_summary='../../results/paper_evidence_completion_20261214/geometry_aggregate.json',
        mesh_summary='../../results/mesh_followup_20261214/verified_summary.json',
        interpretation_limits=['One fixed development split. Transfer across aircraft partitions was not established.',
            'Finite native boundary samples do not certify a continuous Hausdorff bound or aerodynamic fidelity.',
            'Component ablations retain seed123; three-seed checks use one split.'])
    for artifact in state['artifacts']:
        if artifact['id'] == 'clean-pdf':
            artifact['note'] = 'Current reviewed PDF includes common-cohort Tables3-5, current Stage-II results, development disclosure, matched training/loss controls, three seeds on the reference split, repeated/finer mesh results and sampled native CAD distances. Unrelated release and full bibliography checks remain open.'
    source_specs = [('recognition-followup-20261214','../../results/paper_evidence_completion_20261214/recognition_aggregate.json', 'Common-scope and training sensitivity results'),
        ('current-stage2-20261214','../../results/paper_evidence_completion_20261214/stage2/summary.json','Fresh recognition on CAD-v9 rivet endpoints'),
        ('mesh-followup-20261214','../../results/mesh_followup_20261214/verified_summary.json','Fresh repeated/finer mesh experiment and native mesh verification'),
        ('native-distance-20261214','../../results/paper_evidence_completion_20261214/geometry_aggregate.json','Finite native CAD boundary-distance samples')]
    existing = {r['id'] for r in state['authority_sources']}
    for identity, path, scope in source_specs:
        if identity not in existing:
            state['authority_sources'].append(dict(id=identity, kind='verified_experimental_output',
                path_or_reference=path, scope=[scope], status='VERIFIED', last_verified='2026-12-14'))
    save(state_path, state)
    findings_path = ROOT / 'work/paper_consistency_review_20261214/review_findings.json'
    findings = load(findings_path)
    if not (backup / 'review_findings.json').exists():
        shutil.copy2(findings_path, backup / 'review_findings.json')
    resolutions = {
        'R1': ('COMMON_COHORT_REEVALUATED', 'All retained methods and new fixed-split controls use identical7230 rivet targets and148452 negatives. Cosmetic/accuracy scope is separate; the mixed-scope foreground column is removed.'),
        'R2': ('CLAIM_CORRECTED_WITH_DEVELOPMENT_DISCLOSURE', 'Unsupported pre-test-fixed claim removed. Prior test feedback and post-development interpretation are disclosed; independent external evaluation is not asserted.'),
        'R3': ('REEVALUATED_ON_CURRENT_CAD', 'Fresh Stage-II inference and independent native truth binding cover25332 current intermediate faces and812 cosmetic targets; the changed22-model subset is updated.'),
        'R4': ('REPLACED_BY_MATCHED_CONTROL', 'New full-graph control matches200epochs,10800updates,initialweights,LRsequence and supervised-face exposures. The earlier run actually had2000updates; the previous400 figure was incorrect. Batch composition/FLOPs still differ.'),
        'R5': ('FIXED_SPLIT_REPEATS_REPORTED', 'Three seeds for NNConv/GATv2/MLP on one split. Grouped cross-validation was discontinued by request. Loss controls are seed123. Post-development limits remain disclosed.'),
        'R6': ('REPEATED_MESH_AND_SAMPLED_GEOMETRY_REPORTED', 'Three fresh medium timings per endpoint, one finer pair, native mesh reread and finite bidirectional CAD-distance samples are complete. No continuous Hausdorff bound or CFD acceptance is claimed.')}
    for row in findings['findings']:
        if row['id'] in resolutions:
            row.setdefault('previous_finding', row['finding'])
            row['status'], row['finding'] = resolutions[row['id']]
            row['resolved_by'] = 'results/paper_evidence_completion_20261214'
    findings.update(main_tex_sha256=sha(PAPER / 'main.tex'), pdf_sha256=sha(pdf), pdf_pages=built['pages'],
        superseding_review='work/paper_evidence_completion_20261214/delivery_review.json')
    save(findings_path, findings)
    result = dict(status='COMPLETED_AND_PUBLISHED', pdf_sha256=sha(pdf), pages=built['pages'],
        main_tex_sha256=sha(PAPER / 'main.tex'), requested_scope_complete=True, submission_ready=False)
    save(WORK / 'completion.json', result)
    task = load(WORK / 'task_state.json'); task.update(status='COMPLETED', completion=result)
    save(WORK / 'task_state.json', task)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
