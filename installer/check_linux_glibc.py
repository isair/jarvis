"""Check the Linux bundle's imported glibc versions before packaging."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


GLIBC_NAME = re.compile(r'\bName: GLIBC_([0-9]+(?:\.[0-9]+)+)\b')


def version_number(version: str) -> tuple[int, ...]:
    return tuple(int(component) for component in version.split('.'))


def required_glibc(path: Path) -> str | None:
    result = subprocess.run(
        ['readelf', '--version-info', '--wide', str(path)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, 'LC_ALL': 'C'},
    )
    needs = result.stdout.partition('Version needs section ')[2].partition('\n\n')[0]
    return max(GLIBC_NAME.findall(needs), key=version_number, default=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('glibc_baseline')
    args = parser.parse_args()
    baseline = version_number(args.glibc_baseline)

    checked = 0
    compatible = True
    for path in sorted(args.bundle.rglob('*')):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open('rb') as file:
            if file.read(4) != b'\x7fELF':
                continue
        checked += 1
        required = required_glibc(path)
        if required is not None and version_number(required) > baseline:
            compatible = False
            print(f'❌ {path.relative_to(args.bundle)} requires GLIBC_{required}', file=sys.stderr)

    if not checked:
        print(f'❌ No ELF files found in {args.bundle}', file=sys.stderr)
        return 1
    if not compatible:
        print(f'❌ Linux bundle exceeds the glibc {args.glibc_baseline} baseline', file=sys.stderr)
        return 1
    print(f'✅ Checked {checked} ELF files against glibc {args.glibc_baseline}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
