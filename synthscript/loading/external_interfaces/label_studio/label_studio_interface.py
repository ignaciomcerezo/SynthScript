from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote as url_unquote

from shapely import make_valid
from shapely.geometry import Polygon
from tqdm.auto import tqdm

from synthscript.loading.page_xml import save_page_xml
from synthscript.loading.page_xml.constants import (
    LABEL_STUDIO_ANNOTATION_ID,
    LABEL_STUDIO_COMPLETER,
    LABEL_STUDIO_CREATED_AT,
    LABEL_STUDIO_GROUND_TRUTH,
    LABEL_STUDIO_LEAD_TIME,
    LABEL_STUDIO_PROJECT,
    LABEL_STUDIO_TASK_ID,
    LABEL_STUDIO_UNIQUE_ID,
    LABEL_STUDIO_UPDATED_AT,
    LABEL_STUDIO_UPDATER,
    SYNTHSCRIPT_SOURCE,
    SYNTHSCRIPT_SUBINDEX,
)
from synthscript.ocr_units import OCRPage
from synthscript.shared.geometry_processing import calculate_reading_angle
from synthscript.shared.path_bundle import PathBundle

from ..external_interface import ExternalInterface
from .helpers.json_conversor import (
    extract_bounds,
    pair_lines,
)
from .helpers.simplify_export import (
    simplify_tasks,
)
from .helpers.sync_manifest import (
    SyncManifest,
    TaskExport,
    is_label_studio_xml,
    task_fingerprint,
    xml_filenames,
)
from .ls_typed_dicts import (
    RectangleResult,
    SimplifiedAnnotation,
    SimplifiedTask,
)

if TYPE_CHECKING:
    from label_studio_sdk import Client


def _make_client(*, url: str, api_key: str) -> Client:
    try:
        from label_studio_sdk import Client
    except ModuleNotFoundError as exc:
        if exc.name != "label_studio_sdk":
            raise
        raise ImportError(
            "Online Label Studio operations need label-studio-sdk."
            " Install it with pip install synthscript[label-studio]"
        ) from exc

    return Client(url=url, api_key=api_key)


class _LSUsersManager:
    def __init__(self):
        self.usernames: list[str] | None = None

    def __getitem__(self, index: int | None) -> str:
        if index is None or self.usernames is None:
            return "Offline/Unknown"
        elif index < len(self.usernames):
            return self.usernames[index]
        else:
            return "Impossible username"

    def update_usernames(self, usernames: list[str]):
        self.usernames = usernames

    def __repr__(self):
        return f"<_LSUsersManager with usernames={self.usernames}.>"


class LabelStudioInterface(ExternalInterface):
    """
    Manages Label Studio integration by pulling remote tasks and
    transforming them directly into serialized dataset artifacts.
    """

    slots = (
        "project_id",
        "server_url",
        "token",
        "online",
        "paths",
        "usernames",
    )

    def __init__(
        self,
        server_url: str,
        token: str,
        project_id: int = 4,
        online: bool = True,
    ):
        self.online = online
        self.project_id = project_id
        self.token = token
        self.url = server_url
        self._usernames: _LSUsersManager = _LSUsersManager()

    @classmethod
    def from_env(
        cls,
        online: bool = True,
        project_id: int = 4,
        ls_token: str | None = None,
        ls_server_url: str | None = None,
        token_env_var: str = "LS_TOKEN",
        url_env_var: str = "LS_URL",
    ) -> LabelStudioInterface:
        if (token_env_var not in os.environ) and (ls_token is None):
            raise ValueError(
                f"{token_env_var} no está presente en las variables de entorno."
            )
        if (url_env_var not in os.environ) and (ls_server_url is None):
            raise ValueError(
                f"{url_env_var} no está presente en las variables de entorno."
            )

        token = ls_token if ls_token is not None else str(os.getenv(token_env_var))
        url = (
            ls_server_url if ls_server_url is not None else str(os.getenv(url_env_var))
        )

        obj = cls(url, token, project_id, online)
        return obj

    def __repr__(self):
        return f"<LabelStudioInterface with URL {self.url}>"

    def test_connection_successful(self) -> bool:
        try:
            client = _make_client(url=self.url, api_key=self.token)
            client.check_connection()
            print("LSI Connection successful.")
            return True
        except ImportError as exc:
            print(f"LSI Connection unsuccessful: {exc}")
            return False
        except Exception:
            print("LSI Connection unsuccessful.")
            return False

    @staticmethod
    def _get_latest_update_of_project(project) -> datetime | None:
        """Return the timestamp of the most recently updated remote task."""
        response = project.get_paginated_tasks(
            ordering=["-updated_at"],
            page=1,
            page_size=1,
        )
        tasks = response.get("tasks", [])
        if not tasks:
            return None

        updated_at = tasks[0]["updated_at"]
        if isinstance(updated_at, datetime):
            parsed = updated_at
        else:
            parsed = datetime.fromisoformat(str(updated_at).replace("Z", "+00:00"))

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _page_xml_creation_time(path: Path) -> datetime:
        file_stat = path.stat()
        timestamp = getattr(file_stat, "st_birthtime", None)
        if timestamp is None:
            timestamp = file_stat.st_ctime if os.name == "nt" else file_stat.st_mtime
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)

    def annotations_are_up_to_date(
        self,
        paths: PathBundle,
        project=None,
    ) -> bool:
        """Check whether all local PAGE files are newer than Label Studio."""
        page_xml_files = tuple(paths.page_xml_path.glob("*.xml"))
        if not page_xml_files:
            return False

        if project is None:
            ls_client = _make_client(url=self.url, api_key=self.token)
            project = ls_client.get_project(id=self.project_id)

        latest_remote_update = self._get_latest_update_of_project(project)
        if latest_remote_update is None:
            return False

        oldest_local_creation = min(
            self._page_xml_creation_time(path) for path in page_xml_files
        )
        return oldest_local_creation >= latest_remote_update

    def _update_usernames(self, ls_client: Client | None = None) -> None:
        if ls_client is None:
            ls_client = _make_client(url=self.url, api_key=self.token)

        users = ls_client.get_users()
        user_ids = [user.id for user in users]
        ordered_usernames: list[str] = []
        if user_ids:
            for x in range(max(user_ids) + 1):
                matching = [u.username for u in users if u.id == x]
                if matching:
                    ordered_usernames.append(matching[0])
                else:
                    ordered_usernames.append("Impossible LS user")
        self._usernames.update_usernames(ordered_usernames)

    def fetch_simplified_tasks(self) -> list[SimplifiedTask]:
        """Pulls task data from Label Studio and simplifies."""
        if not self.online:
            print(f"LSI configured with online={self.online}; skipping remote fetch.")
            return []

        ls_client = _make_client(url=self.url, api_key=self.token)
        project = ls_client.get_project(id=self.project_id)

        self._update_usernames(ls_client)
        print("Downloading and simplifying tasks from Label Studio...")
        raw_tasks_data = project.export_tasks()
        raw_tasks_data.sort(
            key=lambda t: t.get("id", 0) if isinstance(t, dict) else t.id
        )

        return simplify_tasks(raw_tasks_data)

    def users(self) -> _LSUsersManager:
        return self._usernames

    def parts_managed(self):
        return {"annotations"}

    def parts_required(self):
        return {"raw_images", "background_images", "stroke_images"}

    def setup(self, paths: PathBundle, *, force: bool = False) -> None:
        """Synchronize PAGE-XML with a complete Label Studio export."""
        if not self.online:
            print(
                f"LSI configured with online={self.online}; "
                "keeping local generated data."
            )
            return

        tasks = self.fetch_simplified_tasks()
        directory = paths.page_xml_path
        previous = SyncManifest.load(paths, self.url, self.project_id)
        manifest = SyncManifest(
            version=1, server_url=self.url, project_id=self.project_id
        )
        owned = previous.files if previous else set()
        changed: list[tuple[SimplifiedTask, TaskExport]] = []
        expected: set[str] = set()
        seen: set[int] = set()
        for task in tasks:
            if task.id in seen:
                raise ValueError(f"Duplicate Label Studio task {task.id}.")
            seen.add(task.id)
            if not task.annotations:
                continue
            entry = self._task_export(paths, task)
            if expected.intersection(entry.files):
                raise ValueError(
                    f"Multiple Label Studio tasks target page {entry.page!r}."
                )
            expected.update(entry.files)
            if (
                not force
                and previous is not None
                and previous.tasks.get(task.id) == entry
                and all((directory / name).is_file() for name in entry.files)
            ):
                manifest.tasks[task.id] = entry
            else:
                for name in entry.files:
                    path = directory / name
                    if path.exists() and not is_label_studio_xml(path):
                        raise FileExistsError(
                            f"Unrelated PAGE-XML already exists: {path}"
                        )
                changed.append((task, entry))

        obsolete = owned - expected
        if changed:
            # Invalidate old fingerprints before replacing any files. Keep ownership
            # across interruptions, including newly added annotation subindices.
            pending = (owned | expected) - manifest.files
            manifest.pending = sorted(pending)
            manifest.save(directory)
            try:
                for task, entry in tqdm(
                    changed, desc="Converting pages into XML format..."
                ):
                    self._export_task(paths, task, entry.page)
                    manifest.tasks[task.id] = entry
                    pending.difference_update(entry.files)
            except Exception:
                manifest.pending = sorted(pending)
                manifest.save(directory)
                raise
            manifest.pending = []

        for name in obsolete:
            path = directory / name
            if path.exists() and is_label_studio_xml(path):
                path.unlink()
        if changed or manifest != previous:
            manifest.save(directory)

    def _task_export(self, paths: PathBundle, task: SimplifiedTask) -> TaskExport:
        page = Path(url_unquote(task.data.image_url)).stem
        metadata = [
            self._annotation_metadata(task.id, index, ann)
            for index, ann in enumerate(task.annotations)
        ]
        images = (
            paths.get_raw_image_path(page),
            paths.get_stroke_image_path(page),
            paths.get_background_image_path(page),
        )
        return TaskExport(
            page=page,
            files=xml_filenames(paths, page, len(task.annotations)),
            fingerprint=task_fingerprint(task, metadata, images),
        )

    def _annotation_metadata(
        self, task_id: int, subindex: int, ann: SimplifiedAnnotation
    ) -> dict[str, object]:
        return {
            LABEL_STUDIO_TASK_ID: task_id,
            LABEL_STUDIO_COMPLETER: self._usernames[ann.completed_by],
            LABEL_STUDIO_UPDATER: self._usernames[ann.updated_by],
            LABEL_STUDIO_ANNOTATION_ID: ann.id,
            LABEL_STUDIO_PROJECT: ann.project,
            LABEL_STUDIO_UNIQUE_ID: ann.unique_id,
            LABEL_STUDIO_GROUND_TRUTH: ann.ground_truth,
            LABEL_STUDIO_CREATED_AT: ann.created_at,
            LABEL_STUDIO_UPDATED_AT: ann.updated_at,
            LABEL_STUDIO_LEAD_TIME: ann.lead_time,
            SYNTHSCRIPT_SUBINDEX: subindex,
            SYNTHSCRIPT_SOURCE: "Label Studio",
        }

    def _export_task(self, paths: PathBundle, task: SimplifiedTask, page: str) -> None:
        task_id = task.id
        raw_image_path = paths.get_raw_image_path(page)
        stroke_image_path = paths.get_stroke_image_path(page)
        background_image_path = paths.get_background_image_path(page)
        stroke = paths.load_stroke_image(page)
        background = paths.load_background_image(page)
        if stroke.shape != background.shape:
            raise ValueError(
                f"Stroke and background images for page {page!r} must have "
                "identical dimensions."
            )
        height, width = stroke.shape[:2]

        for subindex, simplified_ann in enumerate(task.annotations):
            transcriptions: list[str] = []
            poly_coords: list[list[tuple[float, float]]] = []
            ids: list[str] = []
            rotations: list[float] = []

            results = simplified_ann.result
            try:
                box2text, id2boxres, id2txtres = pair_lines(results)
            except ValueError as exc:
                raise ValueError(f"Task {task_id} {exc}") from exc

            trios = [
                (
                    id2boxres[key],
                    id2txtres[box2text[key]],
                    f"{key}-{box2text[key]}",
                )
                for key in id2boxres
                if key in box2text and box2text[key] in id2txtres
            ]

            for trio in trios:
                box_result = trio[0]
                txt_result = trio[1]
                transcription = txt_result.value.text
                assert len(transcription) == 1
                transcriptions.append(transcription[0])

                percentage_bounds = extract_bounds(box_result)
                assert len(percentage_bounds) > 3
                pixel_bounds = [
                    (
                        min(max(float(x), 0.0), 100.0) * width / 100.0,
                        min(max(float(y), 0.0), 100.0) * height / 100.0,
                    )
                    for x, y in percentage_bounds
                ]
                polygon = Polygon(pixel_bounds)
                if not polygon.is_valid:
                    repaired = make_valid(polygon)
                    polygon = (
                        repaired
                        if isinstance(repaired, Polygon)
                        else repaired.convex_hull
                    )
                if polygon.is_empty or not isinstance(polygon, Polygon):
                    raise ValueError(
                        f"Label Studio region {trio[2]!r} has no usable polygon."
                    )
                poly_coords.append(list(polygon.exterior.coords)[:-1])

                ids.append(trio[2])

                if isinstance(box_result, RectangleResult):
                    rotations.append(box_result.value.rotation)
                else:
                    rotations.append(calculate_reading_angle(polygon))

            metadata = self._annotation_metadata(task_id, subindex, simplified_ann)
            ocr_page = OCRPage(
                transcriptions=transcriptions,
                polygon_coords=poly_coords,
                line_ids=ids,
                rotations=rotations,
                page_id=page,
                stroke=stroke,
                background=background,
                metadata={
                    key: str(value)
                    for key, value in metadata.items()
                    if value is not None
                },
            )
            save_page_xml(
                ocr_page,
                paths.get_page_xml_path(page, subindex),
                raw_image_path=raw_image_path,
                stroke_image_path=stroke_image_path,
                background_image_path=background_image_path,
                metadata=metadata,
                verify_image_data=False,
                # we don't need to reopen images, header only
            )
