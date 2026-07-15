from studio.config import load_config


def test_config_loads_and_resolves_paths() -> None:
    config = load_config()
    assert config.generation.batch_size == 10
    assert config.generation.target_dataset_size == 200
    assert 0.0 <= config.quality.identity_threshold <= 1.0
    assert config.paths.datasets.is_absolute()
    assert config.paths.workflows.name == "workflows"


def test_training_preset_path_resolved() -> None:
    config = load_config()
    assert config.training.preset.is_absolute()
    assert config.training.preset.exists()
