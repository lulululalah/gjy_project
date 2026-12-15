"""Build and rasterise the exact evidence revision, without publishing it."""
from collections import Counter
from pathlib import Path
import hashlib, json, os, re, shutil, subprocess, sys
from PIL import Image, ImageDraw, ImageOps
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
PAPER = ROOT / 'paper/manuscript'
BUILD = WORK / 'latex'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    evidence = json.loads((WORK / 'integration.json').read_text(encoding='utf-8'))
    assert evidence['main_tex_sha256'] == sha(PAPER / 'main.tex')
    text = (PAPER / 'main.tex').read_text(encoding='utf-8')
    registry = json.loads((PAPER / 'figures/current_assets.json').read_text(encoding='utf-8'))
    assert registry['main_tex_sha256'] == sha(PAPER / 'main.tex')
    assert all(sha(PAPER / a['path']) == a['sha256'] for a in registry['assets'])
    all_tex = '\n'.join(p.read_text(encoding='utf-8') for p in PAPER.rglob('*.tex'))
    labels = re.findall(r'\\label\{([^}]+)\}', all_tex)
    refs = re.findall(r'\\(?:ref|eqref|pageref)\{([^}]+)\}', all_tex)
    cites = {key.strip() for group in re.findall(r'\\(?:[A-Za-z]*cite[A-Za-z]*)(?:\[[^\]]*\])*\{([^}]+)\}', all_tex) for key in group.split(',')}
    bibliography = re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', (PAPER / 'references.bib').read_text(encoding='utf-8'))
    assets = set(re.findall(r'\{(figures/[^{}]+\.(?:png|jpg|jpeg|pdf))\}', all_tex, re.I))
    structure = dict(undefined_references=sorted(set(refs) - set(labels)),
        duplicate_labels=[key for key, n in Counter(labels).items() if n > 1],
        missing_citations=sorted(cites - set(bibliography)),
        duplicate_bibliography_keys=[key for key, n in Counter(bibliography).items() if n > 1],
        missing_assets=[p for p in assets if not (PAPER / p).exists()],
        unregistered_assets=sorted(assets - {a['path'] for a in registry['assets']}),
        forbidden_route_wording=re.findall(r'\b(?:pre[- ]?config\w*|routes?)\b', all_tex, re.I))
    assert not any(structure.values()), structure
    before = (WORK / 'manuscript_before/main.tex').read_text(encoding='utf-8')
    candidate = '\n\n'.join(p for p in text.split('\n\n') if p not in set(before.split('\n\n'))) + '\n'
    (WORK / 'candidate.txt').write_text(candidate, encoding='utf-8')
    audit_script = Path('C:/Users/25117/.codex/skills/academic-writing-skills/scripts/audit_candidate_text.py')
    audit = subprocess.run([sys.executable, '-B', str(audit_script), str(PAPER / 'manuscript_state.json'), str(WORK / 'candidate.txt'), '--json'], capture_output=True, text=True, encoding='utf-8')
    (WORK / 'candidate_audit.json').write_text(audit.stdout, encoding='utf-8')
    parsed = json.loads(audit.stdout)
    assert parsed['status'] in ['PASS', 'FINDINGS'], parsed
    BUILD.mkdir(exist_ok=True)
    for suffix in ['aux', 'bbl', 'bcf', 'out', 'run.xml']:
        previous = ROOT / 'work/paper_consistency_review_20261214/latex' / ('main.' + suffix)
        if previous.exists() and not (BUILD / previous.name).exists():
            shutil.copy2(previous, BUILD / previous.name)
    env = os.environ.copy()
    env['TEXINPUTS'] = str(BUILD).replace('\\', '/') + ';' + env.get('TEXINPUTS', '')
    command = ['latexmk.exe', '-pdf', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-outdir=' + str(BUILD).replace('\\', '/'), 'main.tex']
    with (WORK / 'build_console.log').open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, cwd=PAPER, env=env, stdout=stream, stderr=subprocess.STDOUT)
    assert result.returncode == 0, (WORK / 'build_console.log').read_text(errors='replace')[-3000:]
    log = (BUILD / 'main.log').read_text(errors='replace')
    assert not re.search(r'undefined (references|citations)', log, re.I)
    reader = PdfReader(BUILD / 'main.pdf')
    pages = [page.extract_text() for page in reader.pages]
    (WORK / 'pdf_text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{p}' for i, p in enumerate(pages)), encoding='utf-8')
    focus = [i for i, p in enumerate(pages, 1) if re.search(r'Table[3-9]:|25,332|Trainingconfiguration|379,152', re.sub(r'\s', '', p))]
    subprocess.run(['pdftoppm', '-r', '75', '-png', str(BUILD / 'main.pdf'), str(WORK / 'page')], check=True, capture_output=True)
    paths = [WORK / f'page-{i:02d}.png' for i in range(1, len(pages)+1)]
    assert all(path.is_file() for path in paths)
    for start in range(0, len(paths), 4):
        sheet = Image.new('RGB', (1240, 1800), 'white')
        draw = ImageDraw.Draw(sheet)
        for offset, path in enumerate(paths[start:start+4]):
            with Image.open(path).convert('RGB') as picture:
                thumb = ImageOps.contain(picture, (610, 860))
            x = (offset % 2) * 620 + (620 - thumb.width) // 2
            y = (offset // 2) * 900 + 25
            sheet.paste(thumb, (x, y)); draw.text((x, y - 18), f'Page {start+offset+1}', fill='black')
        sheet.save(WORK / f'sheet_{start//4+1:02d}.png')
    for page in focus:
        subprocess.run(['pdftoppm', '-f', str(page), '-singlefile', '-r', '140', '-png', str(BUILD / 'main.pdf'), str(WORK / f'focus_{page:02d}')], check=True, capture_output=True)
    save(WORK / 'build_review.json', dict(status='BUILT_VISUAL_REVIEW_PENDING', pages=len(pages),
        main_tex_sha256=sha(PAPER / 'main.tex'), pdf_sha256=sha(BUILD / 'main.pdf'),
        candidate_sha256=sha(WORK / 'candidate.txt'), candidate_audit_status=parsed['status'],
        structure=structure, referenced_assets=len(assets), focus_pages=focus,
        overfull_warnings=[line for line in log.splitlines() if 'Overfull' in line],
        build_command=command, submission_ready=False))
    print('BUILT', len(pages), 'pages; focus pages', focus)


if __name__ == '__main__':
    main()
