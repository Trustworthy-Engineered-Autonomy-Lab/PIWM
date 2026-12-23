#!/usr/bin/env python3
"""Copy SAM weights with regular IO to a job-owned temporary directory."""
from pathlib import Path
import hashlib
import shutil
import sys


def stage_checkpoint(source,target):
    source,target=Path(source),Path(target)
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(target)
    needed=source.stat().st_size
    free=shutil.disk_usage(target.parent).free
    if free<needed+(512<<20):
        raise OSError(f'Insufficient temporary disk space: need {(needed+(512<<20))/(1<<30):.2f} GiB; free {free/(1<<30):.2f} GiB')
    print(f'[stage] Copying SAM checkpoint to temporary storage: {target}',flush=True)
    digest=hashlib.sha256()
    with source.open('rb') as src,target.open('xb') as dst:
        for block in iter(lambda:src.read(8<<20),b''):
            digest.update(block);dst.write(block)
    if target.stat().st_size!=needed:
        raise OSError('Temporary checkpoint copy has the wrong size.')
    copied=hashlib.sha256()
    with target.open('rb') as handle:
        for block in iter(lambda:handle.read(8<<20),b''):copied.update(block)
    if copied.hexdigest()!=digest.hexdigest():raise OSError('Staged SAM checkpoint SHA256 mismatch.')
    print('[stage] Temporary SAM checkpoint copy complete; SHA256 verified: '+digest.hexdigest(),flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: stage_checkpoint.py SOURCE TARGET')
    stage_checkpoint(*sys.argv[1:])
