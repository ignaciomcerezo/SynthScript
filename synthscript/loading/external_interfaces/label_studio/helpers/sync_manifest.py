import json
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from synthscript.loading.page_xml.constants import SYNTHSCRIPT_SOURCE, page_tag
from synthscript.loading.page_xml.validation import (
    PageXMLValidationError,
    parse_xml_document,
)
from synthscript.shared.path_bundle import PathBundle

from ..ls_typed_dicts import SimplifiedTask


class TaskExport(BaseModel):
    fingerprint: str
    page: str
    files: list[str]


class SyncManifest(BaseModel):
    version: Literal[1]
    server_url: str
    project_id: int
    tasks: dict[int, TaskExport] = Field(default_factory=dict)
    pending: list[str] = Field(default_factory=list)

    @property
    def files(self) -> set[str]:
        files = set(self.pending)
        for entry in self.tasks.values():
            files.update(entry.files)
        return files

    @field_validator("pending")
    @classmethod
    def check_filenames(cls, names: list[str]) -> list[str]:
        if any(Path(name).name != name or not name.endswith(".xml") for name in names):
            raise ValueError("Expected local XML filenames.")
        return names

    @classmethod
    def load(
        cls, paths: PathBundle, server_url: str, project_id: int
    ) -> "SyncManifest | None":
        path = paths.page_xml_path / "sync_manifest.json"
        try:
            manifest = cls.model_validate_json(path.read_bytes())
        except (FileNotFoundError, ValidationError):
            return None
        if manifest.server_url != server_url or manifest.project_id != project_id:
            return None
        for entry in manifest.tasks.values():
            if entry.files != xml_filenames(paths, entry.page, len(entry.files)):
                return None
        return manifest

    def save(self, directory: Path) -> None:
        path = directory / "sync_manifest.json"
        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.write_text(self.model_dump_json(indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def xml_filenames(paths: PathBundle, page: str, count: int) -> list[str]:
    return [paths.get_page_xml_path(page, index).name for index in range(count)]


def is_label_studio_xml(path: Path) -> bool:
    """Protect manual PAGE files that occupy a generated filename."""
    try:
        root = parse_xml_document(path).getroot()
    except PageXMLValidationError:
        return False
    source = root.find(
        f"{page_tag('Metadata')}/{page_tag('MetadataItem')}[@name='{SYNTHSCRIPT_SOURCE}']"
    )
    return source is not None and source.get("value") == "Label Studio"


def task_fingerprint(
    task: SimplifiedTask,
    metadata: list[dict[str, object]],
    image_paths: tuple[Path, Path, Path],
) -> str:
    annotations = task.model_dump(
        mode="json", include={"annotations": {"__all__": {"result"}}}
    )
    images = []
    for path in image_paths:
        stat = path.stat()
        images.append((str(path), stat.st_size, stat.st_mtime_ns))

    payload = json.dumps(
        {
            "task_id": task.id,
            "image_url": task.data.image_url,
            "annotations": annotations,
            "metadata": metadata,
            "images": images,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()
