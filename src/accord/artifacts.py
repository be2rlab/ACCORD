"""Versioned metadata and manifests for ACCORD run artifacts.

The manifest is intentionally independent of the mapping implementation so it
can be consumed by future multi-agent fusion jobs without importing a model or
starting an Engine.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid


SCHEMA = 'accord.multi_agent'
SCHEMA_VERSION = 1
_TRANSFORM_CONVENTION = 'T_parent_child maps child coordinates into parent coordinates'
_REQUIRED_RUN_FILES = (
    'run.json',
    'events.jsonl',
    'trajectory.tum',
    'camera_trajectory.tum',
    'map_trajectory.tum',
    'map_trajectory_final.tum',
    'map/map_index.json',
)
_OPTIONAL_RUN_FILES = (
    'map/graph.json',
)
_COMPLETED_REQUIRED_FILES = (
    'run.json',
    'map/map_index.json',
)
_ID_RE = re.compile(r'^[^/\\\x00-\x1f]+$')


def validate_id(value, name='identifier'):
    if not isinstance(value, str) or not value.strip() or not _ID_RE.fullmatch(value):
        raise ValueError(f'{name} must be a non-empty opaque identifier')
    return value


def new_run_id():
    """Return a collision-resistant identifier for one execution."""
    return uuid.uuid4().hex


def _sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _file_entry(root, path):
    path = Path(path)
    absolute = path if path.is_absolute() else root / path
    if not absolute.is_file():
        raise FileNotFoundError(f'manifest input is not a file: {absolute}')
    return dict(path=absolute.relative_to(root).as_posix(), size=absolute.stat().st_size,
                sha256=_sha256(absolute))


def _run_status(run):
    path = run / 'run.json'
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _files(run):
    files = []
    for relative in (*_REQUIRED_RUN_FILES, *_OPTIONAL_RUN_FILES):
        path = run / relative
        if path.is_file():
            files.append(_file_entry(run, path))
    submaps = run / 'map' / 'submaps'
    if submaps.is_dir():
        files.extend(_file_entry(run, path) for path in sorted(submaps.glob('*.npz')))
    descriptors = run / 'descriptors'
    if descriptors.is_dir():
        desc_index = descriptors / 'index.json'
        if desc_index.is_file():
            files.append(_file_entry(run, desc_index))
        files.extend(_file_entry(run, path) for path in sorted(descriptors.glob('*.npz')))
    return files


def _config_sha256(metadata):
    config = metadata.get('config')
    if not isinstance(config, dict):
        return None
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _quality_counters(metadata):
    keys = ('poses', 'windows', 'loops_closed', 'vision_failed', 'pose_age_p50_s', 'pose_age_p95_s')
    return {k: metadata[k] for k in keys if k in metadata}


def build_manifest(run, agent_id, run_id=None, session_id=None, status=None):
    """Build a manifest for a completed or partially written local run.

    Existing single-agent runs remain valid without a manifest. This function
    only describes files that are present and leaves validation to
    :func:`validate_manifest`.
    """
    run = Path(run).resolve()
    if not run.is_dir():
        raise FileNotFoundError(f'run directory does not exist: {run}')
    validate_id(agent_id, 'agent_id')
    if run_id is not None:
        validate_id(run_id, 'run_id')
    if session_id is not None:
        validate_id(session_id, 'session_id')
    run_status = _run_status(run)
    metadata = dict(run_status or {})
    config = metadata.get('config') if isinstance(metadata.get('config'), dict) else {}
    return {
        'schema': SCHEMA,
        'schema_version': SCHEMA_VERSION,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'agent_id': agent_id,
        'run_id': run_id or metadata.get('run_id') or new_run_id(),
        'session_id': session_id,
        'dataset': metadata.get('dataset'),
        'sequence': metadata.get('sequence'),
        'model': config.get('model'),
        'config_sha256': _config_sha256(metadata),
        'coordinate_frame': f'odom_{agent_id}',
        'transform_convention': _TRANSFORM_CONVENTION,
        'time_unit': 'ns',
        'length_unit': 'm',
        'handedness': 'right',
        'status': status or metadata.get('state'),
        'quality_counters': _quality_counters(metadata),
        'files': _files(run),
    }


def write_manifest(run, agent_id, run_id=None, session_id=None, status=None):
    """Write ``manifest.json`` atomically and return its parsed value."""
    run = Path(run).resolve()
    manifest = build_manifest(run, agent_id, run_id, session_id, status)
    temporary = run / 'manifest.tmp.json'
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(run / 'manifest.json')
    return manifest


def validate_manifest(manifest, root=None, require_files=True, require_completed_files=False):
    """Validate a manifest and optionally its referenced files.

    Returns the normalized manifest. Raises ``ValueError`` for schema/content
    errors and ``FileNotFoundError`` for missing referenced files.
    """
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be an object')
    if manifest.get('schema') != SCHEMA:
        raise ValueError(f'unsupported manifest schema: {manifest.get("schema")!r}')
    if manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'unsupported manifest schema version: {manifest.get("schema_version")!r}')
    validate_id(manifest.get('agent_id'), 'agent_id')
    validate_id(manifest.get('run_id'), 'run_id')
    if manifest.get('session_id') is not None:
        validate_id(manifest.get('session_id'), 'session_id')
    for field in ('coordinate_frame', 'transform_convention', 'time_unit', 'length_unit', 'handedness'):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f'{field} must be a non-empty string')
    if manifest['time_unit'] != 'ns' or manifest['length_unit'] != 'm' or manifest['handedness'] != 'right':
        raise ValueError('unsupported units or coordinate handedness')
    if manifest['transform_convention'] != _TRANSFORM_CONVENTION:
        raise ValueError('unsupported transform convention')
    files = manifest.get('files')
    if not isinstance(files, list):
        raise ValueError('manifest files must be a list')
    seen = set()
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            raise ValueError('each manifest file must contain a path')
        path = Path(entry['path'])
        if path.is_absolute() or '..' in path.parts or path.as_posix() in seen:
            raise ValueError(f'invalid or duplicate manifest path: {entry["path"]!r}')
        seen.add(path.as_posix())
        if require_files:
            if root is None:
                raise ValueError('root is required when require_files is true')
            actual = Path(root) / path
            if not actual.is_file():
                raise FileNotFoundError(f'manifest file is missing: {actual}')
            if actual.stat().st_size != entry.get('size') or _sha256(actual) != entry.get('sha256'):
                raise ValueError(f'manifest checksum mismatch: {path}')
    if require_completed_files:
        missing = [rel for rel in _COMPLETED_REQUIRED_FILES if rel not in seen]
        if missing:
            raise ValueError(f'manifest missing required completed run files: {missing}')
    return manifest


def read_manifest(path, require_files=True, require_completed_files=False):
    """Read and validate a manifest file."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    return validate_manifest(manifest, path.parent, require_files=require_files,
                             require_completed_files=require_completed_files)
