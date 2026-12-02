from conveyor_counter import paths


def test_project_root_contains_pyproject() -> None:
    assert (paths.PROJECT_ROOT / "pyproject.toml").is_file()


def test_paths_are_inside_project() -> None:
    for p in (paths.RAW_DIR, paths.MODELS_DIR, paths.CONFIGS_DIR):
        assert p.is_relative_to(paths.PROJECT_ROOT)
