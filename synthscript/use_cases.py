from pathlib import Path

from synthscript.loading.external_interfaces.external_interface import ExternalInterface
from synthscript.shared.path_bundle import PathBundle


def setup(
    external_interfaces: list[ExternalInterface],
    root_path: PathBundle | Path | str | None = None,
):
    """
    Set up the dataset using the external interfaces in dependency order.
    """
    paths = (
        PathBundle(root_path) if not isinstance(root_path, PathBundle) else root_path
    )
    managed_by = {}
    sorted_external_interfaces = []
    while external_interfaces:
        ready = []
        pending = []
        for interface in external_interfaces:
            if interface.parts_required().issubset(managed_by):
                ready.append(interface)
            else:
                pending.append(interface)

        if not ready:
            raise ValueError(
                "The external interfaces cannot be set up because some required "
                "parts are missing, the dependencies are circular or too restrictive."
            )

        for interface in ready:
            for part in interface.parts_managed():
                if part in managed_by:
                    raise ValueError(
                        f"External interface conflict: {managed_by[part]} and "
                        f"{interface} both manage {part}."
                    )
                managed_by[part] = interface

        sorted_external_interfaces.extend(ready)
        external_interfaces = pending

    for interface in sorted_external_interfaces:
        interface.setup(paths)
