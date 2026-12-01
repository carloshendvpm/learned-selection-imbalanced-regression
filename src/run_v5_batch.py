"""Noninteractive V5 runner, usable on a local machine or Colab CLI VM."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import stat
import sys
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            path = Path(item.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in item.filename or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError('Unsafe ZIP member: ' + item.filename)
            if not (destination / path).resolve().is_relative_to(destination):
                raise ValueError('ZIP member escapes destination.')
        if z.testzip() is not None:
            raise ValueError('ZIP checksum failure.')
        z.extractall(destination)


def split_file(path, chunk_bytes=4 * 1024 * 1024):
    path = Path(path)
    parts = []
    with path.open('rb') as stream:
        for index, data in enumerate(iter(lambda: stream.read(chunk_bytes), b'')):
            part = path.with_name(path.name + f'.part{index:04d}')
            part.write_bytes(data)
            parts.append({'name': part.name, 'bytes': len(data), 'sha256': sha256(part)})
    return parts


def join_parts(parts, directory, destination, expected_hash):
    directory, destination = Path(directory), Path(destination)
    with destination.open('wb') as stream:
        for part in parts:
            assert Path(part['name']).name == part['name'] and '\\' not in part['name']
            path = directory / part['name']
            assert path.stat().st_size == part['bytes'] and sha256(path) == part['sha256']
            with path.open('rb') as source:
                shutil.copyfileobj(source, stream)
    assert sha256(destination) == expected_hash


def export_results(output, destination):
    output, destination = Path(output), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {'review': destination / 'meta_des_v5_review.zip',
             'full': destination / 'meta_des_v5_results.zip'}
    for kind, path in paths.items():
        temporary = path.with_suffix('.tmp.zip')
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
            for member in sorted(output.rglob('*')):
                if member.is_file() and (kind == 'full' or member.name != 'traces.npz'):
                    z.write(member, str(member.relative_to(output)))
        temporary.replace(path)
    manifest = {kind: {'name': p.name, 'bytes': p.stat().st_size, 'sha256': sha256(p), 'parts': split_file(p)}
                for kind, p in paths.items()}
    (destination / 'export_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def run(source, output, registration_path, archive_dir=None, datasets=None, max_folds=None):
    import meta_des_v5 as v5
    import analyze_v5
    source, output = Path(source), Path(output)
    registration = json.loads(Path(registration_path).read_text())
    assert registration['code_sha256'] == v5.CODE_HASH, 'Frozen engine changed.'
    assert registration['analysis_sha256'] == analyze_v5.ANALYSIS_HASH, 'Frozen analysis changed.'
    assert registration['comparisons'] == [list(pair) for pair in analyze_v5.PAIRS]
    config = v5.V5Config(**registration['config'])
    original = json.loads((source / 'protocol_before_execution.json').read_text())
    assert original['code_sha256'] == v5.SOURCE_HASH
    if datasets is None:
        assert original['datasets'] == registration['datasets']
        assert len(list(source.glob('*/*/seed_101/fold_*/trace_arrays.npz'))) == 150
    output.mkdir(parents=True, exist_ok=True)
    registration_file = output / 'registration_before_fit.json'
    if registration_file.exists():
        assert json.loads(registration_file.read_text()) == registration
    else:
        v5.v4.base.atomic_json(registration_file, registration)
    # Record delivery separately from the frozen experimental registration.
    v5.v4.base.atomic_json(output / 'batch_execution.json', {
        'started_utc': datetime.now(timezone.utc).isoformat(), 'runner_sha256': sha256(__file__),
        'python': sys.version, 'execution': 'noninteractive Python; no MCP/browser automation',
        'functional_subset': datasets, 'max_folds': max_folds})
    for name in ['meta_des_experiments.py', 'meta_des_v4.py', 'analyze_v4.py',
                 'meta_des_v5.py', 'analyze_v5.py', 'run_v5_batch.py']:
        shutil.copy2(Path(__file__).resolve().parent / name, output / name)
    shutil.copytree(source / 'dataset_source', output / 'dataset_source', dirs_exist_ok=True)
    try:
        results, failures = v5.run_suite(source, output, config, datasets=datasets, max_folds=max_folds)
        assert not failures, f'{len(failures)} folds failed; see failures_current.json.'
        complete = datasets is None and max_folds is None
        print('V5_GATE_FITS_DONE: starting strict trace audit.', flush=True)
        if archive_dir is not None:
            export_results(output, archive_dir)
            print('V5_PREAUDIT_CHECKPOINT_ARCHIVES_SAVED', flush=True)
        summary = analyze_v5.analyze(output, source, require_complete=complete, emit=complete)
        if complete:
            assert summary['complete'] and summary['audited'] and len(results) == 1650
        print('V5_BATCH_COMPLETED', json.dumps({'folds': summary['completed_folds'],
            'evaluations': len(results), 'audited': summary['audited'], 'complete': summary['complete']}), flush=True)
        return summary
    finally:
        if archive_dir is not None:
            print('V5_EXPORTING_FINAL_ARCHIVES', flush=True)
            manifest = export_results(output, archive_dir)
            print('V5_EXPORTS', json.dumps(manifest), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--source-dir', type=Path)
    source.add_argument('--source-archive', type=Path)
    parser.add_argument('--source-workdir', type=Path, default=Path('/content/meta_des_v5_source'))
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive-dir', type=Path)
    parser.add_argument('--resume-archive', type=Path)
    args = parser.parse_args(argv)
    if args.source_archive:
        from meta_des_v5 import SOURCE_ARCHIVE_HASH
        assert sha256(args.source_archive) == SOURCE_ARCHIVE_HASH, 'V4.1 archive hash mismatch.'
        safe_extract(args.source_archive, args.source_workdir)
        args.source_dir = args.source_workdir
    if args.resume_archive:
        safe_extract(args.resume_archive, args.output)
    run(args.source_dir, args.output, args.registration, args.archive_dir)


if __name__ == '__main__':
    main()
