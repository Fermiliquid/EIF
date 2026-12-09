"""Export EIF source code for a ChatGPT Project; no market data is read."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('eif_source_snapshot.txt'))
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / 'src/eif').is_dir() or not (root / 'pyproject.toml').is_file():
        parser.error('Run from the EIF project root or provide --root.')
    files = [root / 'pyproject.toml']
    for folder in ('src/eif', 'scripts', 'tests'):
        files.extend(p for p in (root / folder).rglob('*.py')
                     if not p.is_symlink() and not any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(root).parts))
    files = sorted(set(files), key=lambda p: p.relative_to(root).as_posix())
    output = args.output if args.output.is_absolute() else root / args.output
    sections = ['EIF SOURCE SNAPSHOT', f'Exported (UTC): {datetime.now(timezone.utc).isoformat()}',
                'Source files only. No raw or processed market data, environment files, or logs.',
                '', 'FILE INDEX']
    sections.extend(p.relative_to(root).as_posix() for p in files)
    for path in files:
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f'Unsafe source path: {path}')
        content = path.read_text(encoding='utf-8')
        sections.extend(['', '=' * 80, f'FILE: {path.relative_to(root).as_posix()}', '=' * 80, content.rstrip('\n')])
    payload = ('\n'.join(sections) + '\n').encode('utf-8')
    output.write_bytes(payload)
    print(f'Exported {len(files)} files to {output}')
    print(f'Size: {len(payload):,} bytes')
    print(f'SHA256: {hashlib.sha256(payload).hexdigest()}')
    print('Review the snapshot for embedded credentials or sensitive code before uploading.')


if __name__ == '__main__':
    main()
