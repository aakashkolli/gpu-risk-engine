def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: marks tests as requiring a CUDA GPU (deselect with '-m \"not gpu\"')",
    )
