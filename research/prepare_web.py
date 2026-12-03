"""Build the local GitHub Pages site from a release ZIP and README-adjacent sources."""
import argparse
from pathlib import Path
from shutil import copyfile, copyfileobj
from zipfile import ZipFile

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, default=Path('local-web'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with ZipFile(args.archive) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if path.parts[:1] != ('dist',) or member.is_dir():
                continue
            target = (args.out / Path(*path.parts[1:])).resolve()
            if not target.is_relative_to(args.out.resolve()):
                raise ValueError('Unexpected archive path')
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(member) as source, target.open('wb') as dest:
                copyfileobj(source, dest)
    overlay = Path(__file__).resolve().parents[1] / 'reviewlens-web/dist/assets/bami'
    if overlay.is_dir():
        for path in overlay.iterdir():
            if path.is_file():
                copyfile(path, args.out / 'assets' / 'bami' / path.name)
    cover = Path(__file__).resolve().parents[1] / 'reviewlens-cover'
    for path in cover.iterdir():
        if path.name == 'index.html':
            copyfile(path, args.out / path.name)
        elif path.suffix in {'.js', '.css', '.webp'}:
            copyfile(path, args.out / 'assets' / path.name)
    print(f'python -m http.server 8000 --directory "{args.out}"')
