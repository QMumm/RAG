"""Prove index commits and rollbacks survive independent Python processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = """
import json
import sys
from pathlib import Path

from test_service import FakeEmbedder, FakeGenerator, FakeReranker
from rag_learning import api
from rag_learning.config import Settings
from rag_learning.service import IndexRebuildError

api.create_providers = lambda _: (FakeEmbedder(), FakeGenerator(), FakeReranker())
service = api.create_service(Settings(data_dir=Path(sys.argv[1])))
mode = sys.argv[2]
try:
    if mode == 'seed':
        service.ingest('lesson.txt', b'Old extraction explains retrieval evidence.')
    elif mode in {'replace', 'rollback'}:
        document = service.repository.list_documents()[0]
        Path(document.stored_path).write_bytes(b'New extraction explains neural networks.')
        if mode == 'rollback':
            with service.repository._connect() as connection:
                connection.execute(
                    "CREATE TRIGGER reject_pointer BEFORE INSERT ON settings "
                    "WHEN NEW.key='index_collection_name' "
                    "BEGIN SELECT RAISE(ABORT, 'simulated commit failure'); END"
                )
            try:
                service.rebuild_index(reparse_documents=True)
            except IndexRebuildError:
                pass
            else:
                raise AssertionError('The pointer failure was not exercised')
        else:
            service.rebuild_index(reparse_documents=True)
    result = service.query('extraction')
    print(json.dumps({
        'status': service.health()['status'],
        'text': result['sources'][0]['text'],
        'document_id': result['sources'][0]['document_id'],
        'collection': service.vector_store._collection.name,
        'stored_collection': service.repository.get_index_collection_name(),
    }))
finally:
    service.close()
"""


def run_worker(directory, mode):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT / "tests")))
    result = subprocess.run(
        [sys.executable, "-c", WORKER, str(directory), mode], cwd=ROOT,
        env=environment, capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("operation", ["replace", "rollback"])
def test_index_replacement_survives_process_restart(tmp_path, operation):
    before = run_worker(tmp_path, "seed")
    changed = run_worker(tmp_path, operation)
    restarted = run_worker(tmp_path, "read")
    assert restarted == changed
    assert restarted["status"] == "ok"
    assert restarted["document_id"] == before["document_id"]
    if operation == "rollback":
        assert restarted["collection"] == before["collection"]
        assert restarted["stored_collection"] == before["stored_collection"]
        assert restarted["text"] == before["text"]
    else:
        assert restarted["collection"] != before["collection"]
        assert restarted["text"] == "New extraction explains neural networks."
        assert restarted["stored_collection"] == restarted["collection"]
