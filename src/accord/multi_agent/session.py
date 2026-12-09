"""Session manifest parsing and validation for multi-agent ACCORD fusion."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import yaml

from ..artifacts import SCHEMA, SCHEMA_VERSION, read_manifest, validate_id
from ..mapper import sim3

DEFAULT_TRANSFORM_CONVENTION = 'T_parent_child maps child coordinates into parent coordinates'


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    run_id: str
    artifact: Path
    coordinate_frame: str
    time_unit: str
    length_unit: str
    handedness: str
    manifest: dict | None = None
    legacy: bool = False


@dataclass(frozen=True)
class InitialPlacement:
    agent_id: str
    transform: np.ndarray
    kind: str
    source: str


@dataclass(frozen=True)
class SessionSpec:
    schema: str
    schema_version: int
    session_id: str
    reference_agent_id: str
    agents: tuple[AgentSpec, ...]
    initial_placement: dict[str, InitialPlacement] = field(default_factory=dict)

    def agent_map(self):
        return {agent.agent_id: agent for agent in self.agents}


def _resolve_artifact(raw_path, base_dir):
    path = Path(raw_path).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def _validate_agent_entry(entry, base_dir, allow_legacy):
    if not isinstance(entry, dict):
        raise ValueError('each agent entry must be a mapping')
    agent_id = validate_id(entry.get('agent_id'), 'agent_id')
    run_id = validate_id(entry.get('run_id'), 'run_id')
    raw_artifact = entry.get('artifact')
    if not isinstance(raw_artifact, str) or not raw_artifact.strip():
        raise ValueError(f'agent {agent_id} is missing an artifact path')
    coordinate_frame = entry.get('coordinate_frame')
    if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
        raise ValueError(f'agent {agent_id} must specify coordinate_frame')
    time_unit = entry.get('time_unit', 'ns')
    length_unit = entry.get('length_unit', 'm')
    handedness = entry.get('handedness', 'right')
    if time_unit != 'ns' or length_unit != 'm' or handedness != 'right':
        raise ValueError(f'agent {agent_id} has unsupported units or handedness')

    artifact = _resolve_artifact(raw_artifact, base_dir)
    if not artifact.is_dir():
        raise FileNotFoundError(f'agent artifact directory does not exist: {artifact}')
    run_json = artifact / 'run.json'
    map_index = artifact / 'map' / 'map_index.json'
    if not run_json.is_file() or not map_index.is_file():
        raise FileNotFoundError(f'agent {agent_id} artifact lacks run.json or map/map_index.json: {artifact}')

    manifest_path = artifact / 'manifest.json'
    if manifest_path.is_file():
        manifest = read_manifest(manifest_path, require_files=True, require_completed_files=True)
        if manifest['agent_id'] != agent_id:
            raise ValueError(f'manifest agent_id {manifest["agent_id"]!r} does not match session {agent_id!r}')
        if manifest['run_id'] != run_id:
            raise ValueError(f'manifest run_id {manifest["run_id"]!r} does not match session {run_id!r}')
        return AgentSpec(
            agent_id=agent_id,
            run_id=run_id,
            artifact=artifact,
            coordinate_frame=coordinate_frame,
            time_unit=time_unit,
            length_unit=length_unit,
            handedness=handedness,
            manifest=manifest,
            legacy=False,
        )
    if not allow_legacy:
        raise FileNotFoundError(f'agent {agent_id} has no manifest.json and legacy runs are disallowed: {artifact}')
    return AgentSpec(
        agent_id=agent_id,
        run_id=run_id,
        artifact=artifact,
        coordinate_frame=coordinate_frame,
        time_unit=time_unit,
        length_unit=length_unit,
        handedness=handedness,
        manifest=None,
        legacy=True,
    )


def _validate_initial_placements(raw, known_ids):
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError('initial_placement must be a mapping of agent_id -> placement')
    placements = {}
    for agent_id, spec in raw.items():
        if agent_id not in known_ids:
            raise ValueError(f'initial_placement references unknown agent_id: {agent_id!r}')
        if not isinstance(spec, dict):
            raise ValueError(f'initial_placement for {agent_id} must be a mapping')
        kind = spec.get('type', 'sim3')
        if kind not in ('sim3', 'se3'):
            raise ValueError(f'unsupported initial_placement type for {agent_id}: {kind!r}')
        source = spec.get('source', 'user')
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'initial_placement source for {agent_id} must be a non-empty string')
        transform = sim3.validate(spec.get('transform'))
        if kind == 'se3' and abs(sim3.scale(transform) - 1.0) > 1e-4:
            raise ValueError(f'initial_placement for {agent_id} is marked se3 but has scale {sim3.scale(transform):.6f}')
        placements[agent_id] = InitialPlacement(agent_id=agent_id, transform=transform, kind=kind, source=source)
    return placements


def validate_session(data, base_dir=None, allow_legacy=True):
    """Validate a parsed multi-agent session manifest dictionary."""
    if not isinstance(data, dict):
        raise ValueError('session manifest must be a mapping')
    if data.get('schema') != SCHEMA:
        raise ValueError(f'unsupported session schema: {data.get("schema")!r}')
    if data.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'unsupported session schema_version: {data.get("schema_version")!r}')
    session_id = validate_id(data.get('session_id'), 'session_id')
    reference_agent_id = validate_id(data.get('reference_agent_id'), 'reference_agent_id')
    convention = data.get('transform_convention', DEFAULT_TRANSFORM_CONVENTION)
    if convention != DEFAULT_TRANSFORM_CONVENTION:
        raise ValueError(f'unsupported transform convention: {convention!r}')

    raw_agents = data.get('agents')
    if not isinstance(raw_agents, list) or not raw_agents:
        raise ValueError('session must list at least one agent')

    agents = []
    seen_agents, seen_runs = set(), set()
    for entry in raw_agents:
        agent = _validate_agent_entry(entry, base_dir, allow_legacy=allow_legacy)
        if agent.agent_id in seen_agents:
            raise ValueError(f'duplicate agent_id in session: {agent.agent_id!r}')
        if agent.run_id in seen_runs:
            raise ValueError(f'duplicate run_id in session: {agent.run_id!r}')
        seen_agents.add(agent.agent_id)
        seen_runs.add(agent.run_id)
        agents.append(agent)

    if reference_agent_id not in seen_agents:
        raise ValueError(f'reference_agent_id {reference_agent_id!r} is not listed in agents')

    placements = _validate_initial_placements(data.get('initial_placement'), seen_agents)
    return SessionSpec(
        schema=SCHEMA,
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        reference_agent_id=reference_agent_id,
        agents=tuple(agents),
        initial_placement=placements,
    )


def load_session(path, allow_legacy=True):
    """Load and validate a YAML or JSON multi-agent session manifest."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'session manifest does not exist: {path}')
    raw = path.read_text(encoding='utf-8')
    data = json.loads(raw) if path.suffix.lower() == '.json' else yaml.safe_load(raw)
    return validate_session(data, base_dir=path.parent, allow_legacy=allow_legacy)
