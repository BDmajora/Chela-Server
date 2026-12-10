import json

from chelaserver.launch.typed import PROFILES
from chelaserver.version import report


def test_supported_launch_profiles_do_not_depend_on_descriptor_build(tmp_path):
    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"build": 224, "branch": "windows"}))
    value = report({"CHELASERVER_RESOURCES": str(path)})
    assert value["build"] == 224
    assert value["capabilities"]["model_profiles"] == list(PROFILES)
    assert "gemma4" in value["capabilities"]["model_profiles"]
    assert "qwen4exp" in value["capabilities"]["model_profiles"]


def test_supported_profiles_are_reported_without_an_installed_descriptor(tmp_path):
    value = report({"CHELASERVER_RESOURCES": str(tmp_path / "missing.json")})
    assert value["build"] is None
    assert value["capabilities"]["model_profiles"] == list(PROFILES)


def test_gpu_backends_come_from_the_descriptor(tmp_path):
    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"build": 225, "capabilities": {"gpu_backends": ["CUDA"]}}))
    assert report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]["gpu_backends"] == ["CUDA"]
    path.write_text(json.dumps({"build": 225, "capabilities": {"gpu_backends": []}}))
    assert report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]["gpu_backends"] == []


def test_gpu_backends_are_left_out_when_not_recorded_or_not_known(tmp_path):
    path = tmp_path / "resources.json"
    for capabilities in (
        {},
        {"gpu_backends": ["OpenCL"]},
        {"gpu_backends": [["CUDA"]]},
        {"gpu_backends": "CUDA"},
    ):
        path.write_text(json.dumps({"build": 225, "capabilities": capabilities}))
        assert "gpu_backends" not in report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]
    assert (
        "gpu_backends"
        not in report({"CHELASERVER_RESOURCES": str(tmp_path / "missing.json")})["capabilities"]
    )


def test_a_release_reports_its_recorded_version_and_tag(tmp_path):
    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"version": "261119.301", "tag": "261119.301", "build": 301}))
    value = report({"CHELASERVER_RESOURCES": str(path)})
    assert (value["version"], value["tag"]) == ("261119.301", "261119.301")


def test_any_other_build_has_no_tag(tmp_path):
    path = tmp_path / "resources.json"
    for recorded in (
        {"version": "261119.302", "tag": None},
        {"version": "261119.302", "tag": "261119.301"},
        {"version": "261119.302", "tag": "v261119.302"},
        {"version": "0.1.5", "tag": "v0.1.5"},
    ):
        path.write_text(json.dumps({**recorded, "build": 302}))
        value = report({"CHELASERVER_RESOURCES": str(path)})
        assert value["version"] == recorded["version"] and value["tag"] is None


def test_without_a_recorded_version_the_framework_version_stands(tmp_path):
    from chelaserver import __version__

    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"version": None, "build": 266}))
    assert report({"CHELASERVER_RESOURCES": str(path)})["version"] == __version__
    assert report({"CHELASERVER_RESOURCES": str(tmp_path / "missing.json")})["tag"] is None


def test_vision_prompt_cache_capability_comes_from_descriptor_regardless_of_branch(tmp_path):
    path = tmp_path / "resources.json"
    path.write_text(
        json.dumps(
            {
                "build": None,
                "branch": "feat/preview",
                "tag": None,
                "capabilities": {"vision_prompt_cache": True},
            }
        )
    )
    assert report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]["vision_prompt_cache"] is True
    path.write_text(json.dumps({"capabilities": {"vision_prompt_cache": False}}))
    assert report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]["vision_prompt_cache"] is False
    for bad in ({}, {"vision_prompt_cache": "yes"}, {"vision_prompt_cache": 1}):
        path.write_text(json.dumps({"capabilities": bad}))
        caps = report({"CHELASERVER_RESOURCES": str(path)})["capabilities"]
        assert "vision_prompt_cache" not in caps
