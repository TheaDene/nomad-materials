"""The NOMAD uploads of the materials action (its upload groups), behind a
small interface so that the activities can be tested without NOMAD's
database and processing (tests use a fake with the same methods)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class UploadState:
    exists: bool
    processing: bool = False       # a process is running or waiting to run
    status: str = ""               # NOMAD's process_status
    n_entries: int = 0
    n_processed: int = 0
    n_failed: int = 0
    errors: tuple = ()
    complete_time: str = ""        # NOMAD's end of the last process (ISO, UTC)
    complete_epoch: float = 0.0    # the same, seconds since the epoch


class NomadUploads:
    """Uploads of this NOMAD installation (nomad.processing.Upload)."""

    def state(self, upload_id: str) -> UploadState:
        from nomad.processing import ProcessStatus, Upload

        upload = Upload.objects(upload_id=upload_id).first()
        if upload is None:
            return UploadState(exists=False)
        return UploadState(
            exists=True, processing=upload.process_running,
            status=str(upload.process_status),
            n_entries=upload.total_entries_count,
            n_processed=upload.processed_entries_count,
            n_failed=upload.failed_entries_count,
            errors=tuple(upload.errors or ())
            if upload.process_status == ProcessStatus.FAILURE else (),
            complete_time=(upload.complete_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                           if upload.complete_time else ""),
            complete_epoch=_epoch(upload.complete_time))

    def failed_entries(self, upload_id: str) -> list[dict]:
        """Entries whose processing failed: {entry_id, mainfile, errors}."""
        from nomad.processing import Entry, ProcessStatus

        return [{"entry_id": e.entry_id, "mainfile": e.mainfile,
                 "errors": [str(x) for x in (e.errors or [])]}
                for e in Entry.objects(upload_id=upload_id,
                                       process_status=ProcessStatus.FAILURE)]

    def create(self, upload_id: str, user_id: str, name: str) -> None:
        """A new, empty upload with this id, owned by ``user_id``."""
        from datetime import datetime, timezone

        from nomad import files
        from nomad.datamodel import User
        from nomad.processing import Upload

        user = User.get(user_id=user_id)
        if user is None:
            raise ValueError(f"unknown user {user_id}")
        Upload.create(upload_id=upload_id, main_author=user, upload_name=name,
                      upload_create_time=datetime.now(timezone.utc))
        files.StagingUploadFiles(upload_id=upload_id, create=True)

    def raw_file(self, upload_id: str, path: str) -> bytes | None:
        """The content of a file of the upload, None if it has none there."""
        from nomad import files

        upload_files = files.StagingUploadFiles(upload_id)
        if not upload_files.raw_path_exists(path):
            return None
        with upload_files.raw_file(path, "rb") as f:
            return f.read()

    def update_and_process(self, upload_id: str, directory: str | None,
                           delete: list[str]) -> None:
        """Add the files below ``directory`` (merged into the upload's root;
        replacing files of the same path), delete the paths ``delete``, and
        start processing only these files (a NOMAD workflow; returns at
        once). The other entries of the upload are not processed again;
        NOMAD's cleanup re-indexes all of them."""
        from nomad.processing import Upload

        operations = [dict(op="DELETE", path=p) for p in delete]
        if directory is not None:
            operations.append(dict(op="ADD", path=str(directory), target_dir="",
                                   temporary=False))
        Upload.get(upload_id).process_upload(file_operations=operations,
                                             only_updated_files=True)


def _epoch(moment) -> float:
    """A naive UTC datetime (MongoDB's) as seconds since the epoch."""
    from datetime import timezone

    if moment is None:
        return 0.0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()
