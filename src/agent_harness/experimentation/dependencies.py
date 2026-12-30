"""Pinned third-party packages provisioned in the generated-code sandbox."""

PILLOW_DEPENDENCY = "Pillow==13.0.0"
PILLOW_SANDBOX_IMAGE = "lacuna/python-sandbox:3.12-pillow-13.0.0"
SUPPORTED_SANDBOX_DEPENDENCIES = (PILLOW_DEPENDENCY,)


def sandbox_dependencies_available(dependencies: list[str] | tuple[str, ...] | None) -> bool:
    """Match the dependency set against the recipes accepted by the sandbox builder."""
    return not dependencies or tuple(dependencies) == SUPPORTED_SANDBOX_DEPENDENCIES
