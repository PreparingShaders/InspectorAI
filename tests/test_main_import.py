import importlib


def test_import_main_smoke():
    module = importlib.import_module("main")
    assert hasattr(module, "main")


def test_paths_are_absolute():
    import paths
    assert paths.NUTRITION_DB.is_absolute()
    assert paths.WORKOUTS_DB.is_absolute()
    assert paths.FINANCE_DB.is_absolute()
    assert paths.NUTRITION_DB.parent == paths.BASE_DIR
