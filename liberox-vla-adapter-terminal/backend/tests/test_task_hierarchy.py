"""Purpose grouping is metadata; filtering preserves exact scene identities."""
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml
from fastapi import FastAPI

from backend.app.api import datasets as datasets_api
from backend.app.core.config import load_ui_config
from backend.app.services.task_catalog import ConfiguredTaskCatalog
from backend.app.services.task_registry import RegistryTaskCatalog
from backend.app.services.offline_job_service import OfflineJobService
import backend.app.services.task_catalog as tasks_module
from test_training_platform import make_run, service
from test_ui_config_storage import VALID


@pytest.mark.parametrize("families", [
    {}, [{"family_id": "bowl", "label": "Bowl", "task_names": []}],
    [{"family_id": "bowl", "label": "Bowl", "task_names": ["pick", "pick"]}],
    [{"family_id": "bowl", "label": "Bowl", "task_names": ["pick"], "extra": True}],
    [{"family_id": "bowl", "label": "Bowl", "task_names": ["pick"]},
     {"family_id": "other", "label": "Other", "task_names": ["pick"]}],
    [{"family_id": "bowl", "label": "Bowl", "task_names": ["pick"]},
     {"family_id": "bowl", "label": "Other", "task_names": ["place"]}],
])
def test_rejects_ambiguous_family_configuration(tmp_path, families):
    path = tmp_path / "ui.yaml"
    path.write_text(VALID + yaml.safe_dump({"task_families": families}))
    with pytest.raises((TypeError, ValueError)):
        load_ui_config(path)


def test_default_catalog_covers_all_registered_families_and_levels_without_loading_simulators(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    config = load_ui_config(root / "configs/ui_config.yaml")
    # Read the actual BDDL prompts without importing MuJoCo, VLA or GPU libraries.
    def parse(path):
        language = Path(path).read_text().split("(:language", 1)[1].split(")", 1)[0].strip()
        return {"language": language}
    reads = []
    def load_states(_runtime, path):
        reads.append(path)
        return np.zeros((10, 5))
    monkeypatch.setattr(tasks_module.direct, "load_initial_states", load_states)
    catalog = RegistryTaskCatalog(SimpleNamespace(parse_bddl_file=parse), config.task_registry)
    entries = catalog.list_tasks()
    registry = yaml.safe_load(config.task_registry.read_text())
    families = {key: yaml.safe_load((config.task_registry.parent / value).read_text())
                for key, value in registry["families"].items()}
    assert len(entries) == sum(len(family["variants"]) for family in families.values())
    assert all(entry["available"] for entry in entries)
    assert {entry["level"] for entry in entries} == {f"LEVEL{i}" for i in range(1, 5)}
    assert {entry["family_id"] for entry in entries} == set(families)
    assert len({(e["family_id"], e["level"], e["prompt"]) for e in entries}) == len(entries)
    # Collection families (Scene24 L1 etc.) register only the levels used for data collection;
    # offview_bowls is a custom scene stored under tasks/ rather than a LIBERO-X level folder.
    collection_levels = {
        "offview_bowls": {"LEVEL1"},
        "bowls_left_right_of_drainer": {"LEVEL1", "LEVEL2", "LEVEL3"},
        "black_blue_bowls_in_tray": {"LEVEL2"},
        "green_black_bowls_onto_plates": {"LEVEL1"},
        "largest_medium_bowls_in_drainer": {"LEVEL1"},
        "book_and_mug_into_right_caddy": {"LEVEL1"},
    }
    # The 15-task collection families (docs/TASK15.md) register one level each, named in the family id.
    for family_id in families:
        if family_id.startswith("t15_"):
            collection_levels[family_id] = {"LEVEL" + re.search(r"_l(\d)_", family_id)[1]}
    assert collection_levels.keys() <= set(families)
    for family_id, family in families.items():
        variants = [entry for entry in entries if entry["family_id"] == family_id]
        expected_levels = collection_levels.get(family_id, {f"LEVEL{i}" for i in range(1, 5)})
        assert {entry["level"] for entry in variants} == expected_levels
        assert {entry["family_label"] for entry in variants} == {family["label"]}
        for entry in variants:
            bddl, init = catalog.paths(entry["task_id"])
            assert bddl.is_file() and init.is_file()
            if family_id != "offview_bowls":
                assert bddl.stem == init.stem == entry["task_name"]
                assert bddl.parent.name == init.parent.name == entry["level"]
            assert entry["prompt"] == parse(bddl)["language"]
            assert entry["init_state_index_max"] == 9
            assert catalog.initial_state(entry["task_id"], 9).shape == (5,)
    bowl = [e for e in entries if e["family_id"] == "bowl_on_stove"]
    assert len(bowl) == 5 and len({e["family_label"] for e in bowl}) == 1
    assert len([e for e in bowl if e["level"] == "LEVEL4"]) == 2
    assert all(e["task_id"] == f"{e['level']}::{e['task_name']}"
               for e in entries if e["family_id"] != "offview_bowls")
    offview, = [e for e in entries if e["family_id"] == "offview_bowls"]
    assert offview["task_id"] == "custom::offview_bowls::plan_i_v1"
    assert offview["task_name"] == "CUSTOM_offview_bowls_plan_i_v1"
    scene24, = [e for e in entries if e["family_id"] == "green_black_bowls_onto_plates"]
    assert scene24["task_id"] == ("LEVEL1::EXTENSION_KITCHEN_SCENE24_green_bowl_onto_plate_that_is_table_center_"
                                  "and_black_bowl_onto_plate_that_is_next_blue_bowl")
    new_tasks = {
        "bowl_in_drawer_and_close": (
            "EXTENSION_KITCHEN_SCENE5_place_the_yellow_bowl_in_the_bottom_drawer_of_the_white_cabinet_and_close_the_drawer",
            "place the yellow bowl in the bottom drawer of the white cabinet and close the drawer",
        ),
        "stove_off_and_sort_bowls": (
            "EXTENSION_KITCHEN_SCENE32_turn_off_stove_and_smallest_bowl_left_side_drainer_and_medium_bowl_right_side",
            "turn off the stove and place the smallest bowl in the left side of the drainer and the medium bowl in the right side",
        ),
    }
    for family, (name, prompt) in new_tasks.items():
        entry, = [e for e in entries if e["family_id"] == family and e["level"] == "LEVEL1"]
        assert entry["task_id"] == f"LEVEL1::{name}"
        assert entry["prompt"] == prompt
    drawer_level4, = [e for e in entries if e["family_id"] == "bowl_in_drawer_and_close" and e["level"] == "LEVEL4"]
    assert drawer_level4["prompt"] == "place the cream cheese in the bottom drawer of the white cabinet and close the drawer"
    sorting = [e for e in entries if e["family_id"] == "stove_off_and_sort_bowls" and e["level"] in {"LEVEL3", "LEVEL4"}]
    assert len(sorting) == 2 and sorting[0]["prompt"] == sorting[1]["prompt"]
    assert len({e["task_revision_sha256"] for e in sorting}) == 2
    assert len({catalog.paths(e["task_id"])[1] for e in sorting}) == 2
    # Listing and selecting scenes reuse cached metadata; no simulator is loaded.
    catalog.list_tasks()
    assert len(reads) == len(set(reads)) == len(entries)


def test_task_set_filters_before_pagination_counts_and_status_checks(tmp_path, monkeypatch):
    runs = [make_run(tmp_path, str(i), task_id=f"LEVEL{i % 3 + 1}::pick") for i in range(9)]
    current = service(tmp_path, runs)
    checked = []
    def status(run):
        checked.append(run["task_id"])
        return {"status": "READY"}
    current.evaluations = SimpleNamespace(status=status)
    ids = ["LEVEL1::pick", "LEVEL2::pick"]
    page = current.list_runs_page(task_ids=ids, page=2, page_size=5)
    assert page["total"] == page["evaluated_count"] == page["eligible_count"] == 6
    assert page["pages"] == 2 and len(page["items"]) == 1
    assert set(checked) == set(ids)
    assert len(current.list_runs("LEVEL1::pick", task_ids=ids)) == 3
    assert current.list_runs("LEVEL3::pick", task_ids=ids) == []
    assert current.list_runs_page(task_ids=[])["total"] == 0

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)
    monkeypatch.setattr(datasets_api, "run_in_threadpool", inline)
    app = FastAPI()
    app.state.training_dataset_service = current
    app.include_router(datasets_api.router)
    async def request(params):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/datasets/runs", params=params)
            assert response.status_code == 200
            return response.json()
    assert asyncio.run(request([("task_ids", id) for id in ids]))["total"] == 6
    assert asyncio.run(request({"task_ids": ""}))["total"] == 0
    assert asyncio.run(request({"task_id": ids[0]}))["total"] == 3
    assert asyncio.run(request({}))["total"] == 9


def test_frozen_dataset_and_evaluation_history_task_set_filters(tmp_path):
    ids = ["LEVEL1::pick", "LEVEL2::pick", "LEVEL4::drawer"]
    runs = [make_run(tmp_path, str(i), task_id=task) for i, task in enumerate(ids)]
    current = service(tmp_path, runs)
    for run in runs:
        current.create(name=run["id"], task_id=run["task_id"],
                       selection={"mode": "manual", "run_ids": [run["id"]]})
    assert {d["task_id"] for d in current.list(task_ids=ids[:2])} == set(ids[:2])
    assert current.list(task_ids=[]) == []
    assert len(current.list(ids[0])) == 1

    jobs = object.__new__(OfflineJobService)
    jobs.evaluations_root = tmp_path / "evaluations"
    jobs._load_evaluation_manifest = lambda path: json.loads(path.read_text())
    jobs._synchronize_evaluation = lambda path, payload: payload
    jobs._public_evaluation = lambda payload, path, detail: payload
    for i, task in enumerate(ids):
        path = jobs.evaluations_root / str(i) / "date" / "run" / "evaluation.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"task_snapshot": {"task_id": task}}))
    assert len(jobs.list_evaluations(task_ids=ids[:2])) == 2
    assert jobs.list_evaluations(task_ids=[]) == []
    assert len(jobs.list_evaluations(task_id=ids[0])) == 1
