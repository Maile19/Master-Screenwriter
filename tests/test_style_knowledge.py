"""Namespace isolation tests for custom Screenwriter style knowledge."""

from pathlib import Path

from polia_screenwriter.knowledge_store import ScreenwriterKnowledgeStore


def test_style_knowledge_is_namespace_isolated(tmp_path: Path):
    store = ScreenwriterKnowledgeStore(db_path=tmp_path / "kb.db")
    store.ingest(
        "#Style 07",
        [
            {
                "chunk_id": "fantasy_note_1",
                "track": "screenwriter",
                "source_type": "note",
                "source_id": "note:1",
                "title": "Fantasy dialogue",
                "content": "Cold open hook with archaic dialogue and high stakes.",
                "priority": 10,
            }
        ],
    )
    store.ingest(
        "#Style 05",
        [
            {
                "chunk_id": "kdrama_note_1",
                "track": "screenwriter",
                "source_type": "note",
                "source_id": "note:1",
                "title": "K-Drama dialogue",
                "content": "Soft romantic subtext and slow emotional dialogue beats.",
                "priority": 10,
            }
        ],
    )

    fantasy = store.retrieve("#Style 07", "dialogue hook subtext")
    kdrama = store.retrieve("#Style 05", "dialogue hook subtext")
    assert [item["chunk_id"] for item in fantasy] == ["fantasy_note_1"]
    assert [item["chunk_id"] for item in kdrama] == ["kdrama_note_1"]

    assert store.delete("#Style 07", source_type="note", source_id="note:1") == 1
    assert store.retrieve("#Style 07", "dialogue hook subtext") == []
    assert store.retrieve("#Style 05", "dialogue hook subtext")
