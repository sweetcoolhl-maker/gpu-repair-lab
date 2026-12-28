"""Single-writer CPU PyTorch DCP control. Only load temporary checkpoints written here."""

import os
import csv
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
import tempfile
import torch
import torch.distributed.checkpoint as dcp


def state(step):
    return {
        name: torch.full((8192,), step, dtype=torch.int32) for name in ('weight', 'momentum', 'step')
    }


def publish(root, layout, packing, step, halt):
    name = 'shared' if layout == 'overwrite' else str(step)
    writer = dcp.FileSystemWriter(
        root / name,
        single_file_per_rank=packing == 'packed',
        thread_count=1,
        sync_files=True,
        overwrite=True,
    )
    if halt:
        original = writer.fs.create_stream
        count = 0

        @contextmanager
        def stop_after_close(path, mode):
            nonlocal count
            with original(path, mode) as stream:
                yield stream
            if 'w' in mode and str(path).endswith('.distcp'):
                count += 1
                if count == halt:
                    # Only this isolated child exits. No edits to file contents.
                    os._exit(73)

        writer.fs.create_stream = stop_after_close
    dcp.save(state(step), storage_writer=writer, no_dist=True)
    pending = root / 'next'
    pending.write_text(f'{name} {step}')
    os.replace(pending, root / 'CURRENT')


def trial(root, layout, packing, halt):
    publish(root, layout, packing, 7, 0)
    meta = next(root.glob('*/.metadata'))
    original = meta.read_bytes()
    attempt = subprocess.run(
        [sys.executable, __file__, str(root), layout, packing, str(halt)], timeout=60
    )
    assert attempt.returncode == (73 if halt else 0)
    pointer, version = (root / 'CURRENT').read_text().split()
    if halt:
        assert version == '7' and meta.read_bytes() == original
    else:
        assert version == '10'
    restored = state(-1)
    dcp.load(restored, checkpoint_id=root / pointer, no_dist=True)
    values = [int(t[0]) for t in restored.values()]
    assert all(torch.equal(t, torch.full_like(t, v)) for t, v in zip(restored.values(), values))
    assert set(values).issubset({7, 10})
    accepted = values == [int(version)] * 3
    if layout == 'separate' or not halt:
        assert accepted
    files = list(root.glob('*/*.distcp'))
    return [layout, packing, halt, version, *values, int(accepted), len(files)]


def run(out):
    print('Torch', torch.__version__, torch.version.git_version)
    with (out / 'dcp.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'layout packing stop_after_files published weight momentum step agrees data_files'.split()
        )
        for packing, counts in [('packed', [0, 1]), ('split', [0, 1, 2, 3])]:
            for halt in counts:
                for layout in ('overwrite', 'separate'):
                    with tempfile.TemporaryDirectory() as tmp:
                        row = trial(Path(tmp), layout, packing, halt)
                        w.writerow(row)
                        print(*row, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        run(Path(sys.argv[1]))
    elif len(sys.argv) == 5:
        publish(Path(sys.argv[1]), sys.argv[2], sys.argv[3], 10, int(sys.argv[4]))
    else:
        raise SystemExit('expected an output directory')
