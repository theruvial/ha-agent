"""Notes and documents-folder search, with a fake embedder (no Ollama) and temp folders."""
import asyncio
import json
import os
import re
import tempfile
import unittest
import zlib
from pathlib import Path

import aiohttp
from aiohttp import web as aweb

from helpers import calls, discover, make_agent, say, tool
from test_http import LocalServer

from ha_agent import memory
from ha_agent.memory import Docs, EmbedError, Embedder, Notes


class FakeEmbedder:
    """Bag of words hashed into 128 dims: texts sharing words score high, unrelated ones 0."""

    def __init__(self, model="fake"):
        self.model = model
        self.calls: list[tuple[int, str]] = []

    async def embed(self, texts, kind):
        self.calls.append((len(texts), kind))
        out = []
        for t in texts:
            v = [0.0] * 128
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if w not in {"the", "a", "is", "my", "where", "what", "s"}:
                    v[zlib.crc32(w.encode()) % 128] += 1
            out.append(memory._unit(v))
        return out


class TempDir(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class NotesTests(TempDir):
    async def test_save_then_find_by_meaning_not_exact_words(self):
        notes = Notes(self.dir / "notes.json", FakeEmbedder())
        self.assertEqual(await notes.save("The spare house key is under the blue flowerpot", by="Thea"),
                         "saved as note 1")
        await notes.save("Wifi password is on the router sticker")
        out = await notes.search("where's the spare key")
        self.assertIn("note 1", out)
        self.assertIn("flowerpot", out)
        self.assertIn("from Thea", out)
        self.assertNotIn("router", out)
        self.assertIn("no note matches", await notes.search("pizza recipe"))

    async def test_notes_survive_a_restart_and_duplicates_are_skipped(self):
        await Notes(self.dir / "notes.json", FakeEmbedder()).save("Dentist is Dr. Lee")
        again = Notes(self.dir / "notes.json", FakeEmbedder())
        self.assertIn("already saved as note 1", await again.save("dentist is  Dr. Lee"))
        self.assertIn("Dr. Lee", await again.search("dentist"))

    async def test_delete_by_number(self):
        notes = Notes(self.dir / "notes.json", FakeEmbedder())
        await notes.save("Locker code is 4512")
        self.assertIn("deleted note 1", await notes.delete(1))
        self.assertEqual(await notes.search("locker code"), "no notes saved yet")
        self.assertIn("there's no note 7", await notes.delete(7))

    async def test_damaged_file_is_set_aside_not_a_crash(self):
        (self.dir / "notes.json").write_text("{not json", encoding="utf-8")
        notes = Notes(self.dir / "notes.json", FakeEmbedder())
        self.assertEqual(notes.store.entries, [])
        self.assertTrue(list(self.dir.glob("notes.broken-*.json")))

    async def test_vectors_are_stored_compactly(self):
        notes = Notes(self.dir / "notes.json", FakeEmbedder())
        await notes.save("Bins go out on Thursday")
        raw = json.loads((self.dir / "notes.json").read_text(encoding="utf-8"))
        self.assertIsInstance(raw["entries"][0]["vector"], str)   # base64, not a list of floats
        self.assertEqual(raw["meta"]["model"], "fake")


class DocsTests(TempDir):
    def setUp(self):
        super().setUp()
        self.folder = self.dir / "docs"
        (self.folder / "manuals").mkdir(parents=True)
        (self.folder / "manuals" / "dishwasher.md").write_text(
            "# Dishwasher\n\nError E24 means the drain pump is blocked. Clean the filter.\n",
            encoding="utf-8")
        (self.folder / "recipes.txt").write_text("Pancakes: flour, milk, eggs, butter.\n", encoding="utf-8")
        (self.folder / "photo.jpg").write_bytes(b"\xff\xd8 not text")
        (self.folder / ".git").mkdir()
        (self.folder / ".git" / "secret.txt").write_text("drain pump password", encoding="utf-8")

    def docs(self, embedder=None):
        return Docs(self.folder, self.dir / "index.json", embedder or FakeEmbedder())

    async def test_finds_the_right_file(self):
        out = await self.docs().search("dishwasher error E24")
        self.assertIn("manuals", out)
        self.assertIn("dishwasher.md (part 1)", out)
        self.assertIn("drain pump", out)
        self.assertNotIn("Pancakes", out)
        self.assertNotIn("secret", out)            # hidden folders are skipped

    async def test_only_changed_files_are_embedded_again(self):
        emb = FakeEmbedder()
        docs = self.docs(emb)
        self.assertIn("indexed 2 file(s)", await docs.refresh(force=True))
        emb.calls.clear()
        self.assertIn("indexed 0 file(s)", await docs.refresh(force=True))
        self.assertEqual(emb.calls, [])

        recipes = self.folder / "recipes.txt"
        recipes.write_text("Waffles need a waffle iron.\n", encoding="utf-8")
        os.utime(recipes, (1, 1))   # make sure the mtime differs even on a coarse clock
        self.assertIn("indexed 1 file(s)", await docs.refresh(force=True))
        self.assertIn("Waffles", await docs.search("waffle iron"))

        recipes.unlink()
        self.assertIn("removed 1", await docs.refresh(force=True))
        self.assertIn("nothing in the documents folder matches", await docs.search("waffle iron"))

    async def test_index_is_reused_after_a_restart(self):
        await self.docs().refresh(force=True)
        emb = FakeEmbedder()
        self.assertIn("indexed 0 file(s)", await self.docs(emb).refresh(force=True))

    async def test_a_new_embedding_model_reindexes_everything(self):
        await self.docs().refresh(force=True)
        self.assertIn("indexed 2 file(s)", await self.docs(FakeEmbedder("other")).refresh(force=True))

    async def test_refresh_is_throttled_between_searches(self):
        emb = FakeEmbedder()
        docs = self.docs(emb)
        await docs.search("pancakes")
        (self.folder / "new.txt").write_text("Garage code is 7788", encoding="utf-8")
        self.assertIn("nothing", await docs.search("garage code"))   # not re-scanned yet
        docs._checked -= memory.DOC_REFRESH_SECONDS
        self.assertIn("7788", await docs.search("garage code"))

    async def test_missing_folder_is_a_clear_error(self):
        with self.assertRaises(EmbedError):
            await Docs(self.dir / "nope", self.dir / "i.json", FakeEmbedder()).refresh(force=True)

    async def test_long_file_is_split_into_parts(self):
        body = "\n\n".join(f"Paragraph {i} about topic{i} " + "words " * 60 for i in range(40))
        (self.folder / "long.md").write_text(body, encoding="utf-8")
        docs = self.docs()
        await docs.refresh(force=True)
        parts = [e for e in docs.store.entries if e["file"] == "long.md"]
        self.assertGreater(len(parts), 5)
        self.assertTrue(all(len(e["text"]) <= memory.DOC_CHUNK_CHARS * 1.5 for e in parts))
        self.assertIn("topic33", await docs.search("topic33"))


class EmbedderTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefixes_cpu_and_batching(self):
        seen = []

        async def embed(request):
            body = await request.json()
            seen.append(body)
            return aweb.json_response({"embeddings": [[3.0, 4.0] for _ in body["input"]]})

        async with LocalServer([aweb.post("/api/embed", embed)]) as srv, aiohttp.ClientSession() as s:
            e = Embedder(srv.url, "nomic-embed-text", lambda: s)
            vecs = await e.embed([f"t{i}" for i in range(memory.EMBED_BATCH + 1)], "document")
            [q] = await e.embed(["hi"], "query")
        self.assertEqual(len(vecs), memory.EMBED_BATCH + 1)
        self.assertEqual(len(seen), 3)                                 # two batches + the query
        self.assertEqual(seen[0]["input"][0], "search_document: t0")
        self.assertEqual(seen[2]["input"], ["search_query: hi"])
        self.assertEqual(seen[0]["options"], {"num_gpu": 0})
        self.assertAlmostEqual(q[0], 0.6, places=5)                   # normalized (3,4) -> (.6,.8)

    async def test_server_down_or_failing_is_embed_error(self):
        async with aiohttp.ClientSession() as s:
            with self.assertRaises(EmbedError) as cm:
                await Embedder("http://127.0.0.1:9", "m", lambda: s).embed(["x"], "query")
        self.assertIn("isn't answering", str(cm.exception))

        async def boom(_):
            return aweb.json_response({"error": "model 'm' not found"}, status=404)

        async with LocalServer([aweb.post("/api/embed", boom)]) as srv, aiohttp.ClientSession() as s:
            with self.assertRaises(EmbedError) as cm:
                await Embedder(srv.url, "m", lambda: s).embed(["x"], "query")
        self.assertIn("not found", str(cm.exception))


class Wiring(TempDir):
    async def agent(self, *replies, docs=False):
        agent, _, model = await make_agent(*replies, data_dir=self.dir,
                                           docs_dir=self.dir if docs else None)
        self.addAsyncCleanup(agent.close)
        agent.notes.embedder = FakeEmbedder()
        if agent.docs:
            agent.docs.embedder = FakeEmbedder()
        return agent, model

    async def test_search_docs_offered_only_with_a_folder(self):
        # Indexed document search is discoverable only when configured.
        for docs in (False, True):
            with self.subTest(docs=docs):
                agent, model = await self.agent(discover("search_notes"), discover("search_docs"),
                                                say("hi"), docs=docs)
                await agent.chat("c", "hi")
                self.assertNotIn("search_notes", model.requests[0][1].tools)
                self.assertIn("search_notes", model.requests[1][1].tools)
                self.assertEqual("search_docs" in model.requests[2][1].tools, docs)

    async def test_save_note_records_who_said_it(self):
        agent, model = await self.agent(discover("save_note"), calls(tool("save_note", text="Bins go out Thursday")),
                                        say("Saved."))
        reply = await agent.chat("c", "remember bins go out thursday", speaker="Thea", mode="general")
        self.assertEqual(reply.text, "Saved.")
        self.assertEqual(agent.notes.store.entries[0]["by"], "Thea")
        self.assertIn("saved as note 1", model.requests[2][0][-1]["content"])

    async def test_embedding_server_down_reaches_the_model_as_an_error(self):
        agent, model = await self.agent(discover("search_notes"), calls(tool("search_notes", query="bins")), say("Can't check."))
        await agent.notes.save("Bins go out Thursday")

        async def down(texts, kind):
            raise EmbedError("the embedding server (Ollama at x) isn't answering (ClientError)")

        agent.notes.embedder.embed = down
        await agent.chat("c", "when do bins go out", mode="general")
        self.assertTrue(model.requests[2][0][-1]["content"].startswith("error: the embedding server"))

    async def test_index_documents_without_a_folder_says_how_to_set_one(self):
        agent, _ = await self.agent()
        self.assertIn("HA_AGENT_DOCS_DIR", await agent.index_documents())


class DurableMemory(TempDir):
    async def agent(self, *script, **kwargs):
        agent, fake, model = await make_agent(*script, data_dir=self.dir, **kwargs)
        self.addAsyncCleanup(agent.close)
        agent.notes.embedder = FakeEmbedder()
        agent.conversations.embedder = agent.notes.embedder
        return agent, fake, model

    async def test_standing_preference_is_saved_and_recalled_without_a_semantic_match(self):
        first, _, first_model = await self.agent(
            discover("save_note"), calls(tool("save_note", text="Use metric measurements", preference=True)),
            say("Got it."))
        await first.chat("discord:dm:1", "I use metric for everything.", user_id="1", is_dm=True)
        self.assertIn("even without an explicit request", first_model.requests[0][0][0]["content"])
        self.assertIn("saved as note 1", first_model.requests[2][0][-1]["content"])
        await first.close()

        second, _, model = await self.agent(say("Recipe."), say("Recipe."))

        async def down(texts, kind):
            raise EmbedError("offline")

        second.notes.embedder.embed = down
        await second.chat("discord:dm:1", "Give me a soup recipe.", user_id="1", is_dm=True)
        await second.chat("discord:dm:2", "Give me a soup recipe.", user_id="2", is_dm=True)
        self.assertIn('"standing_preferences": ["Use metric measurements"]', model.requests[0][0][-1]["content"])
        self.assertNotIn("Use metric measurements", model.requests[1][0][-1]["content"])

    async def test_personal_memories_recall_only_for_the_same_user_in_private(self):
        first, _, _ = await self.agent(
            discover("save_note"), calls(tool("save_note", text="Pineapple waffles")), say("Saved."))
        await first.notes.save("Old global note")
        await first.chat("discord:dm:1", "remember pineapple waffles", user_id="1", is_dm=True)
        await first.close()
        agent, _, model = await self.agent(say("Yes."), say("No."), say("No."))
        for cid, user, dm in (("discord:dm:1:other", "1", True), ("discord:dm:2", "2", True),
                              ("discord:shared", "1", False)):
            await agent.chat(cid, "pineapple waffles", user_id=user, is_dm=dm)
        prompts = [request[0][-1]["content"] for request in model.requests]
        self.assertIn('"saved_memories": ["Pineapple waffles"]', prompts[0])
        self.assertTrue(all("saved_memories" not in prompt for prompt in prompts[1:]))
        self.assertEqual(agent.notes.list("discord-user:2"), "no notes saved yet")
        self.assertIn("Old global note", agent.notes.list(None))

    async def test_older_thread_context_survives_restart_and_can_be_reset(self):
        first, _, _ = await self.agent(say("Pineapple waffles"), say("Good night"), history_turns=1)
        await first.chat("discord:10", "pineapple waffles", message_id="100")
        await first.chat("discord:10", "good night", message_id="101")
        await first.close()
        agent, _, model = await self.agent(say("Yes."), say("No."), history_turns=1)
        self.assertTrue(agent.has_history("discord:10"))
        await agent.chat("discord:10", "pineapple waffles")
        self.assertIn('"earlier_exchanges": ["User: pineapple waffles', model.requests[0][0][-1]["content"])
        await agent.chat("discord:11", "pineapple waffles")
        self.assertNotIn("earlier_exchanges", model.requests[1][0][-1]["content"])
        duplicate = await agent.chat("discord:10", "good night", message_id="101")
        self.assertTrue(duplicate.duplicate)
        agent.forget("discord:10")
        self.assertFalse(agent.has_history("discord:10"))
        self.assertEqual(await agent.conversations.recall("discord:10", "pineapple waffles"), [])
        self.assertTrue((await agent.chat("discord:10", "good night", message_id="101")).duplicate)

    async def test_correction_and_deletion_are_scoped(self):
        agent, _, _ = await self.agent()
        await agent.notes.save("Plum tart", scope="discord-user:1")
        self.assertIn("error", await agent.notes.edit(1, "Kiwi tart", "discord-user:2"))
        self.assertIn("updated", await agent.notes.edit(1, "Kiwi tart", "discord-user:1"))
        self.assertIn("Kiwi tart", await agent.notes.search("kiwi tart", scope="discord-user:1"))
        self.assertIn("error", await agent.notes.delete(1, scope="discord-user:2"))
        self.assertIn("deleted", await agent.notes.delete(1, scope="discord-user:1"))
        self.assertEqual(agent.notes.list("discord-user:1"), "no notes saved yet")

    async def test_discord_document_rag_requires_a_folder_grant(self):
        docs = self.dir / "manuals"
        docs.mkdir()
        (docs / "washer.txt").write_text("washer instructions", encoding="utf-8")
        grants = self.dir / "grants.json"
        grants.write_text(json.dumps({
            "manuals": {"path": str(docs), "access": "read", "discord_user_ids": ["1"]},
        }), encoding="utf-8")
        agent, _, model = await self.agent(
            discover("search_docs"), say("Unavailable."), discover("search_docs"), say("Available."),
            docs_dir=docs, folder_grants=grants)
        await agent.chat("discord:dm:2", "find my user manual", is_dm=True, user_id="2")
        await agent.chat("discord:dm:1", "find my user manual", is_dm=True, user_id="1")
        self.assertNotIn("search_docs", model.requests[1][1].tools)
        self.assertIn("search_docs", model.requests[3][1].tools)


if __name__ == "__main__":
    unittest.main()
