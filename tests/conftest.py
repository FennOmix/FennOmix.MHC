"""Default suite is offline CPU; old model/GPU integration tests are opt-in."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-model-tests",
        action="store_true",
        default=False,
        help="Run historical integration tests requiring external models and CUDA",
    )


def pytest_collection_modifyitems(config, items):
    for item in items:
        legacy = item.path.name in {"test_api_pseudo.py", "test_pipeline_api.py"}
        if legacy and item.name != "test_load_peptide_embeddings_invalid_extension":
            item.add_marker(pytest.mark.model_assets)
            if not config.getoption("--run-model-tests"):
                item.add_marker(
                    pytest.mark.skip(
                        reason="Requires explicit --run-model-tests, assets, CUDA"
                    )
                )
