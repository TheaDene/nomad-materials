"""The NOMAD upload of a run, behind a small interface so that the
activities can be tested without NOMAD's database and processing
(tests use a fake with the same methods)."""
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
            if upload.process_status == ProcessStatus.FAILURE else ())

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

    def add_and_process(self, upload_id: str, directory: str) -> None:
        """Add the files below ``directory`` (merged into the upload's root)
        and start the upload's processing (a NOMAD workflow; returns at once)."""
        from nomad.processing import Upload

        Upload.get(upload_id).process_upload(file_operations=[dict(
            op="ADD", path=str(directory), target_dir="", temporary=False)])
