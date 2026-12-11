import asyncio

from vectorstore.qdrant_store import VectorStore


class DummyEmbeddingClient:
    async def embed_batch(self, texts):
        return [[float(len(t)) for _ in range(8)] for t in texts]


def test_index_chunks_counts_and_logs_no_repository_or_source_data(monkeypatch, caplog):
    async def _run():
        # Create a minimal CodeChunk-like object
        class Chunk:
            def __init__(self, content, file_path="f.py", language="python", symbol_name="s", chunk_type="function", start_line=1, end_line=2):
                self.content = content
                self.file_path = file_path
                self.language = language
                self.symbol_name = symbol_name
                self.chunk_type = chunk_type
                self.start_line = start_line
                self.end_line = end_line

        chunks = [
            Chunk("def a(): pass", file_path="private/path.py"),
            Chunk("# comment"),
            Chunk("x = 1\n\n\n"),
        ]

        vs = VectorStore()
        # Patch embedding client
        vs.embedding_client = DummyEmbeddingClient()
        vs.vector_dimension = 8

        class FakeQdrantClient:
            def upsert(self, **kwargs):
                return None

        vs.client = FakeQdrantClient()
        monkeypatch.setattr(vs, "ensure_collection", lambda: None)

        with caplog.at_level("INFO", logger="vectorstore.qdrant_store"):
            count = await vs.index_chunks("repository-secret-id", chunks)
        # one chunk is a short comment, two others valid -> should be 2
        assert count == 2
        for sensitive_value in ("repository-secret-id", "private/path.py", "def a(): pass"):
            assert sensitive_value not in caplog.text

    asyncio.run(_run())


def test_migration_upsert_uses_explicit_collection_and_stable_point_ids(monkeypatch):
    from types import SimpleNamespace

    class Chunk:
        content = "def migrated(): return True"
        file_path = "src.py"
        language = "python"
        symbol_name = "migrated"
        chunk_type = "function"
        start_line = 1
        end_line = 1

    class FakeClient:
        def __init__(self):
            self.calls = []

        def upsert(self, **kwargs):
            self.calls.append(kwargs)

    async def run():
        store = VectorStore.__new__(VectorStore)
        store.settings = SimpleNamespace(
            qdrant_collection="production_collection",
            embedding_provider=SimpleNamespace(value="gemini"),
            embedding_model="gemini-embedding-001",
        )
        store.collection_name = "codepilot_gemini_3072"
        store.vector_dimension = 8
        store.client = FakeClient()
        store.embedding_client = DummyEmbeddingClient()
        monkeypatch.setattr(store, "ensure_collection", lambda: None)
        point_id = "stable-point-id"
        metadata = {"migration_generation_id": "generation", "source_file_sha256": "hash"}
        count = await store.index_chunks(
            "repo-id", [Chunk()], point_ids=[point_id], payload_metadata=[metadata], wait=True
        )
        assert count == 1
        call = store.client.calls[0]
        assert call["collection_name"] == "codepilot_gemini_3072"
        assert call["wait"] is True
        point = call["points"][0]
        assert point.id == point_id
        assert point.payload["migration_generation_id"] == "generation"
        assert point.payload["source_file_sha256"] == "hash"

    asyncio.run(run())


def test_constructor_explicit_collection_overrides_production_collection(monkeypatch):
    import sys
    from types import SimpleNamespace

    created = []

    class FakeQdrantClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr(
        "vectorstore.qdrant_store.get_settings",
        lambda: SimpleNamespace(
            qdrant_url="https://qdrant.example.invalid",
            qdrant_api_key="test-key",
            qdrant_collection="production_collection",
            vector_dimension=3072,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        SimpleNamespace(QdrantClient=FakeQdrantClient),
    )

    store = VectorStore(
        collection_name="codepilot_gemini_3072",
        embedding_client=DummyEmbeddingClient(),
        vector_dimension=3072,
    )
    assert store.collection_name == "codepilot_gemini_3072"
    assert store.collection_name != store.settings.qdrant_collection
    assert created[0].kwargs["url"] == "https://qdrant.example.invalid"
