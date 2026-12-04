from collections.abc import Mapping

from backend.core.types import ObjectClass


def class_mapping(overrides: Mapping[str, ObjectClass | None] | None = None) -> dict[str, ObjectClass | None]:
    mapping: dict[str, ObjectClass | None] = {label.value: label for label in ObjectClass}
    mapping.update(
        {
            "cell phone": ObjectClass.PHONE,
            "laptop": ObjectClass.SECOND_SCREEN,
            "tv": ObjectClass.SECOND_SCREEN,
        }
    )
    if overrides:
        mapping.update(overrides)
    return mapping
