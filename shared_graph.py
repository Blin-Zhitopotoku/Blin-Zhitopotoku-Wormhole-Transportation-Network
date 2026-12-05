"""Portable, read-only CSR graph mappings shared by spawned workers.

Only the coordinator parses the NPZ. The persistent cache is content-addressed
by the database hash and checked before use, never pickled into each child.
"""

import hashlib
import json
import mmap
from pathlib import Path
import sys

from wormhole_solver import Network, Problem


VERSION = 1
FIELDS = ('sources', 'targets', 'means', 'variances', 'delays',
          'indptr', 'reverse_ptr', 'reverse_edges')


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare_graph(database, problem, network, cache_root=None):
    from warm_start import ROOT, atomic_json, atomic_write, output_lock
    root = Path(cache_root) if cache_root is not None else ROOT / '.performance-cache' / 'graphs'
    key = file_hash(database)
    folder = root / f'{key}-v{VERSION}-{sys.byteorder}'
    with output_lock(folder):
        manifest = folder / 'graph.json'
        if manifest.exists():
            spec = json.loads(manifest.read_text(encoding='utf-8'))
            binary = folder / spec['binary']
            if (spec['database_sha256'] != key or spec['version'] != VERSION
                    or spec['byteorder'] != sys.byteorder or not binary.is_file()
                    or file_hash(binary) != spec['binary_sha256']):
                raise ValueError('Shared graph cache failed integrity checks; use a fresh --graph-cache directory.')
            return str(manifest.resolve())
        layout = {}
        def write_binary(temporary):
            with temporary.open('wb') as stream:
                for name in FIELDS:
                    values = getattr(problem if hasattr(problem, name) else network, name)
                    code = 'f' if name in ('means', 'variances', 'delays') else 'i'
                    if values.itemsize != 4:
                        raise ValueError('Shared graph requires 32-bit integers and floats.')
                    layout[name] = dict(offset=stream.tell(), count=len(values), code=code)
                    stream.write(memoryview(values).cast('B'))
        # A manifest appears only after the complete binary is durable.
        atomic_write(folder / 'graph.bin', write_binary)
        spec = dict(version=VERSION, database_sha256=key, byteorder=sys.byteorder,
                    binary='graph.bin', binary_sha256=file_hash(folder / 'graph.bin'), arrays=layout,
                    n_nodes=problem.n_nodes, origins=problem.origins, destination=problem.destination,
                    jump_limit=problem.jump_limit, window=problem.window,
                    mean_min=min(problem.means), mean_max=max(problem.means))
        atomic_json(manifest, spec)
        return str(manifest.resolve())


class MappedGraph:
    def __init__(self, manifest):
        manifest = Path(manifest)
        spec = json.loads(manifest.read_text(encoding='utf-8'))
        if spec['version'] != VERSION or spec['byteorder'] != sys.byteorder:
            raise ValueError('Incompatible shared graph format.')
        self.stream = (manifest.parent / spec['binary']).open('rb')
        self.mapping = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.views = {}
        try:
            for name in FIELDS:
                entry = spec['arrays'][name]
                start, count = entry['offset'], entry['count']
                view = memoryview(self.mapping)[start:start+4*count].cast(entry['code'])
                if len(view) != count:
                    raise ValueError('Truncated shared graph.')
                self.views[name] = view
            v = self.views
            self.problem = Problem(*(v[name] for name in FIELDS[:4]), spec['origins'], v['delays'],
                                   spec['destination'], spec['jump_limit'], spec['window'])
            self.problem.__dict__['n_nodes'] = spec['n_nodes']
            self.network = object.__new__(Network)
            self.network.problem = self.problem
            self.network.n_nodes = spec['n_nodes']
            self.network.targets = v['targets']
            for name in FIELDS[5:]:
                setattr(self.network, name, v[name])
            self.network.mean_bounds = (spec['mean_min'], spec['mean_max'])
            self.bytes = len(self.mapping)
        except BaseException:
            self.close()
            raise

    def close(self):
        # NumPy views must be discarded by callers before closing this mapping.
        for view in self.views.values():
            view.release()
        self.views.clear()
        self.mapping.close()
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
