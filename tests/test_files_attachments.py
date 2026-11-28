import json
import os
import tempfile
import unittest
from pathlib import Path

from helpers import calls, discover, make_agent, say, tool

from ha_agent import Attachment, FolderGrantDecision, read_discord_attachments
from ha_agent.files import FileWorkspace


class FolderGrants(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = self.root / "source"
        source.mkdir()
        (source / "manual.txt").write_text("washer instructions", encoding="utf-8")
        grants = self.root / "grants.json"
        grants.write_text(json.dumps({
            "manuals": {"path": str(source), "access": "read", "discord_user_ids": ["123"]},
            "project": {"path": str(source), "access": "read_write", "discord_user_ids": ["123"],
                        "conversation_ids": ["discord:10"]},
        }), encoding="utf-8")
        self.files = FileWorkspace(self.root / "workspaces", grants)

    def use(self, operation, *args, cid="discord:dm:123", user="123", dm=True):
        return self.files.run(cid, user, dm, (), operation, *args)

    def test_grants_check_user_conversation_and_access(self):
        self.assertIn("washer instructions", self.use("read_file", "manuals:manual.txt", 1, 5))
        self.assertIn("read-only", self.use("edit_file", "manuals:manual.txt", "washer", "dryer"))
        self.assertIn("unavailable", self.use("read_file", "manuals:manual.txt", 1, 5, user="456"))
        self.assertIn("unavailable", self.use("list_files", "manuals:", cid="discord:10", dm=False))
        self.assertIn("Created", self.use("write_file", "project:new.txt", "changed", cid="discord:10", dm=False))
        self.assertIn("Moved", self.use("move_file", "project:new.txt", "project:renamed.txt"))
        self.assertIn("renamed.txt", self.use("find_files", "project:", "renamed"))
        self.assertIn("renamed.txt:1", self.use("search_file_contents", "project:", "changed"))
        self.assertIn("unavailable", self.use("list_files", "project:", cid="discord:11", dm=False))

    def test_paths_stay_inside_workspace_or_grant(self):
        self.assertIn("error", self.use("read_file", "manuals:../grants.json", 1, 5))
        self.assertIn("error", self.use("write_file", "C:/test.txt", "outside"))
        self.assertIn("error", self.use("write_file", "NUL.txt", "device"))
        self.assertIn("Created", self.use("write_file", "same.txt", "aa"))
        self.assertIn("exactly once", self.use("edit_file", "same.txt", "a", "b"))
        self.assertIn("error", self.use("read_file", "same.txt", 1, 5, cid="other"))
        os.link(self.root / "grants.json", self.root / "source" / "link.txt")
        self.assertIn("linked", self.use("read_file", "manuals:link.txt", 1, 5))


class Attachments(unittest.IsolatedAsyncioTestCase):
    async def test_entire_file_is_available_for_edit_and_return(self):
        raw = b"a" * 3100 + b"\r\nTarget line\r\n"
        agent, fake, model = await make_agent(
            discover("copy_file"), calls(tool("copy_file", source="attachment:1", destination="updated.txt")),
            discover("edit_file"), calls(tool("edit_file", path="updated.txt", old="Target line", new="Updated")),
            discover("send_file"), calls(tool("send_file", path="updated.txt")), say("Here is the edit."),
            fast_path=True)
        self.addAsyncCleanup(agent.close)
        reply = await agent.chat("discord:10", "Edit this and send it back",
                                 user_id="123", message_id="100", attachments=[Attachment("upload.txt", raw)])
        self.assertNotIn("Target line", model.requests[0][0][-1]["content"])
        self.assertIn('"truncated": true', model.requests[0][0][-1]["content"])
        self.assertEqual([(file.filename, file.data) for file in reply.files],
                         [("updated.txt", raw.replace(b"Target line", b"Updated"))])
        self.assertEqual(fake.calls, [])
        self.assertFalse(agent.has_history("discord:10"))
        duplicate = await agent.chat("discord:10", "Edit this and send it back", message_id="100")
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(len(model.requests), 7)

    async def test_adapter_keeps_readable_files_when_an_upload_fails(self):
        class Upload:
            def __init__(self, filename, data, content_type=None, size=100):
                self.filename, self.data, self.content_type, self.size = filename, data, content_type, size

            async def read(self):
                if isinstance(self.data, bytes):
                    return self.data
                raise OSError("download went away")

        items = await read_discord_attachments([
            Upload("down.md", None), Upload("ok.md", b"Washer notes"),
            Upload("picture.png", None, "image/png"), Upload("huge.txt", None, size=300_000),
            Upload("fifth.md", b"Ignored"),
        ])
        agent, _, model = await make_agent(say("Washer notes."), fast_path=True)
        self.addAsyncCleanup(agent.close)
        reply = await agent.chat("discord:10", "", user_id="123", attachments=items)
        self.assertIn("Washer notes", model.requests[0][0][-1]["content"])
        self.assertEqual(len(reply.attachment_errors), 4)


class DiscordInteractions(unittest.IsolatedAsyncioTestCase):
    async def setup_agent(self, *script):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        agent, _, model = await make_agent(*script, data_dir=self.root, folder_approver_ids=["900"])
        self.addAsyncCleanup(agent.close)
        return agent, model

    async def test_request_defaults_to_write_and_ask_requires_fresh_approval(self):
        agent, model = await self.setup_agent()
        original, revised = self.root / "original", self.root / "revised"
        original.mkdir()
        revised.mkdir()
        model.replies.extend([
            discover("request_folder_access"),
            calls(tool("request_folder_access", path=str(original))),
            calls(tool("request_folder_access", path=str(revised))),
            discover("write_file"), calls(tool("write_file", path="revised:new.txt", content="done")),
            say("Done."),
        ])
        requests = []

        async def approve(request):
            requests.append(request)
            if len(requests) == 1:
                return FolderGrantDecision("ask", "900", f'Please grant "{revised}" instead.')
            self.assertFalse(agent.files.aliases("discord:10", "123", False))
            return FolderGrantDecision("yes", "900")

        await agent.chat("discord:10", f'Please grant "{original}"', user_id="123", approve_folder=approve)
        self.assertEqual([request.access for request in requests], ["read_write", "read_write"])
        self.assertEqual(requests[0].approver_ids, ("900",))
        self.assertEqual((revised / "new.txt").read_text(), "done")
        again = FileWorkspace(self.root / "workspaces")
        self.assertEqual(again.aliases("discord:10", "123", False), ["revised"])
        self.assertEqual(again.aliases("discord:dm:123", "123", True), [])
        self.assertEqual(again.aliases("discord:10", "333", False), [])

    async def test_unmentioned_paths_and_unauthorized_approval_do_not_grant_access(self):
        agent, model = await self.setup_agent()
        folder = str(self.root)
        model.replies.extend([
            discover("request_folder_access"),
            calls(tool("request_folder_access", path=folder)),
            say("No access."),
            discover("request_folder_access"),
            calls(tool("request_folder_access", path=folder)),
            say("No access."),
        ])
        calls_seen = []

        async def approve(request):
            calls_seen.append(request)
            return FolderGrantDecision("yes", "123")

        await agent.chat("discord:10", "Please grant access", user_id="123", approve_folder=approve)
        self.assertFalse(calls_seen)
        await agent.chat("discord:10", f'Please grant "{folder}"', user_id="123", approve_folder=approve)
        self.assertEqual(len(calls_seen), 1)
        self.assertEqual(agent.files.aliases("discord:10", "123", False), [])

    async def test_approved_folder_is_visible_and_usable_on_later_turns_and_after_restart(self):
        agent, model = await self.setup_agent()
        folder = self.root / "project"
        folder.mkdir()
        model.replies.extend([
            discover("request_folder_access"), calls(tool("request_folder_access", path=str(folder))),
            say("Granted."),
            discover("request_folder_access"), calls(tool("request_folder_access", path=str(folder))),
            discover("write_file"), calls(tool("write_file", path=str(folder / "later.txt"), content="later")),
            say("Wrote the file."),
        ])
        approvals = []

        async def approve(request):
            approvals.append(request)
            return FolderGrantDecision("yes", "900")

        await agent.chat("discord:10", f'Please grant "{folder}"', user_id="123", approve_folder=approve)
        await agent.chat("discord:10", "Write a file in that folder.", user_id="123", approve_folder=approve)
        self.assertEqual(len(approvals), 1)
        self.assertIn('"alias": "project:"', model.requests[3][0][-1]["content"])
        self.assertIn("Already authorized", model.requests[5][0][-1]["content"])
        self.assertEqual((folder / "later.txt").read_text(), "later")
        await agent.close()

        restarted, _, restarted_model = await make_agent(
            discover("read_file"), calls(tool("read_file", path=str(folder / "later.txt"))),
            say("Read it."), say("No grant."), data_dir=self.root)
        self.addAsyncCleanup(restarted.close)
        await restarted.chat("discord:10", "Read that file.", user_id="123")
        self.assertIn("Authorized folders", restarted_model.requests[0][0][-1]["content"])
        self.assertIn("1: later", restarted_model.requests[2][0][-1]["content"])
        await restarted.chat("discord:10", "Read that file.", user_id="456")
        self.assertNotIn("Authorized folders", restarted_model.requests[3][0][-1]["content"])
        denied = restarted.files.run("discord:11", "123", False, (), "read_file", str(folder / "later.txt"), 1, 5)
        self.assertIn("outside folders authorized", denied)

    async def test_yes_no_clarification_is_returned_to_the_model(self):
        agent, model = await self.setup_agent(
            discover("ask_user"), calls(tool("ask_user", question="Should I include examples?")), say("Okay."))

        async def ask(request):
            self.assertEqual((request.question, request.user_id, request.conversation_id),
                             ("Should I include examples?", "123", "discord:10"))
            return False

        await agent.chat("discord:10", "Draft a readme", user_id="123", ask_user=ask)
        self.assertIn("answered No", model.requests[-1][0][-1]["content"])
