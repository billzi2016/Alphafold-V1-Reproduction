from af1_repro.data.paths import ProjectPaths


def test_discover_project_paths() -> None:
    paths = ProjectPaths.discover()
    assert paths.project_root.name == "Alphafold-V1-Reproduction"
    assert paths.configs_dir.name == "configs"

