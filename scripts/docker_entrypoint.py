"""Refresh image-owned workers without replacing downloaded engine runtimes."""

import os
import shutil
import sys
from pathlib import Path


def prepare_engines(source: Path, target: Path, bundled_kitten: Path) -> None:
    for worker in source.rglob('*'):
        if worker.is_file():
            destination = target / worker.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Replace the destination rather than following links in the volume.
            temp = destination.with_name(destination.name + '.image-update')
            temp.unlink(missing_ok=True)
            shutil.copyfile(worker, temp)
            temp.replace(destination)
    if bundled_kitten.is_dir():
        kitten = target / 'kitten_tts'
        marker = target / '.docker-kitten-initialized'
        if not marker.exists():
            if not (kitten / '.ready').exists():
                shutil.copytree(bundled_kitten / '.venv', kitten / '.venv', symlinks=True, dirs_exist_ok=True)
                (kitten / '.ready').touch()
            marker.touch()


if __name__ == '__main__':
    prepare_engines(Path('/opt/tts/workers'), Path('/app/engines'), Path('/opt/tts/kitten-runtime'))
    os.execvp(sys.argv[1], sys.argv[1:])
