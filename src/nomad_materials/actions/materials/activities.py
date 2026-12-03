"""Activities of the materials action (ACTION_PLAN.md step 5): all I/O and
computation. Heavy modules (matid, dscribe, spglib, the materials_db
pipeline) are imported inside the activity functions only, so that loading
the entry point and the workflow sandbox stay light.

Planned activities, each with its input model in models.py:

    prepare_run              PrepareRunInput
    fetch_chunk              FetchChunkInput
    compute_chunk            ComputeChunkInput
    compute_neighbors        ComputeNeighborsInput
    create_upload            CreateUploadInput
    build_entries_chunk      BuildEntriesChunkInput
    start_processing         StartProcessingInput
    get_processing_status    GetProcessingStatusInput
    finalize_run             FinalizeRunInput

Every activity takes (run_id, chunk_index) or run_id, skips work whose
output already exists and writes files atomically (.tmp + rename).
"""

# the activities registered on the CPU worker; filled in step 5
ACTIVITIES: list = []
