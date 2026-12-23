from importlib.resources import files
from pathlib import Path


def write_examples(destination: Path) -> int:
    """Copy packaged starter files without overwriting user files."""
    resources = files("open_stack_llm").joinpath("examples")
    examples = {
        resource.name: resource.read_bytes()
        for resource in sorted(resources.iterdir(), key=lambda item: item.name)
        if resource.is_file() and resource.name.endswith((".yaml", ".jsonl"))
    }
    if not examples:
        raise OSError("The installation is missing the bundled quickstart files.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in examples:
        target = destination / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Quickstart file already exists: {target}")

    created = []
    try:
        for name, content in examples.items():
            target = destination / name
            with target.open("xb") as stream:
                created.append(target)
                stream.write(content)
    except OSError:
        for target in reversed(created):
            target.unlink(missing_ok=True)
        raise
    return len(created)
