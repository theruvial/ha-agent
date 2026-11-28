"""Timers: parsing, firing, cancelling, surviving a restart, and the tools the model sees."""
import asyncio
import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

from helpers import calls, discover, make_agent, say, tool

from ha_agent.timers import Timers, parse_duration


class Parsing(unittest.TestCase):
    NOW = datetime(2026, 11, 24, 17, 0)

    def test_durations(self):
        for text, secs in [("10 minutes", 600), ("1h30m", 5400), ("90s", 90), ("5", 300),
                           ("half an hour", 1800), ("an hour and a half", 5400),
                           ("2 hours and 15 minutes", 8100), ("for 3 min", 180), ("in 20 min", 1200),
                           ("1.5 hours", 5400), ("10 min 30 s", 630), ("a quarter of an hour", 900)]:
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text, self.NOW), secs)

    def test_clock_times_count_to_the_next_one(self):
        for text, secs in [("at 1730", 1800), ("17:30", 1800), ("1730", 1800), ("5:30pm", 1800),
                           ("at 9am", 16 * 3600), ("at 1700", 24 * 3600)]:
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text, self.NOW), secs)

    def test_nonsense_is_a_helpful_error(self):
        for text, msg in [("soonish", "can't read"), ("10 parsecs", "unknown time unit"),
                          ("25:00", "isn't a valid time"), ("13pm", "isn't a valid time"), ("", "no duration")]:
            with self.subTest(text=text), self.assertRaises(ValueError) as cm:
                parse_duration(text, self.NOW)
            self.assertIn(msg, str(cm.exception))


class ClaimCheck(unittest.TestCase):
    def test_made_up_timer_claims_are_caught(self):
        from ha_agent.modes import claims_timer_action
        for text in ["Pasta timer cancelled ⏱️ — nothing running now.", "Timer set for 10 minutes.",
                     "I've set a timer for the tea.", "Your timer ends at 1842.",
                     "Done! The timer will go off in 5 minutes."]:
            with self.subTest(text=text):
                self.assertTrue(claims_timer_action(text))

    def test_offers_questions_and_unrelated_text_are_not_claims(self):
        from ha_agent.modes import claims_timer_action
        for text in ["Want me to set a timer?", "How long should the timer be?",
                     "If you'd like, I can set a timer.", "Pasta takes about 10 minutes.",
                     "The sun set at 1650.", "The capital of Peru is Lima."]:
            with self.subTest(text=text):
                self.assertFalse(claims_timer_action(text))

    def test_refusals_are_not_claims(self):
        # "Timers aren't set up here" got the model sent back to call a timer tool that refuses.
        from ha_agent.modes import claims_timer_action
        for text in ["Timers aren't set up here.", "I can't set a timer here.", "Nothing was cancelled.",
                     "No timer is running.", "I wasn't able to set the timer, sorry."]:
            with self.subTest(text=text):
                self.assertFalse(claims_timer_action(text))
        for text in ["Timer set. It won't ring until 5.", "No problem, timer set for 5 min."]:
            with self.subTest(text=text):
                self.assertTrue(claims_timer_action(text))

    def test_capability_lists_trip_the_reply_check(self):
        # Why the gate below exists: describing timers reads like a claim.
        from ha_agent.modes import claims_timer_action
        self.assertTrue(claims_timer_action("I can control your lights, set timers and cancel them."))


class TimerGate(unittest.TestCase):
    def test_timer_requests_open_the_gate(self):
        from ha_agent.modes import asked_about_timers
        for text in ["set a timer for 10 minutes for the pasta", "cancel the pasta timer",
                     "remind me to check the oven in 20 min", "wake me at 7", "alarm for 6am",
                     "ping me in an hour", "tea for 4 minutes please", "how long is left?",
                     "any reminders running?"]:
            with self.subTest(text=text):
                self.assertTrue(asked_about_timers(text))

    def test_other_messages_keep_it_shut(self):
        from ha_agent.modes import asked_about_timers
        for text in ["what are your capabilities", "what can you do?", "turn off the bed fan",
                     "how many minutes are in a day?", "what's the capital of France?", ""]:
            with self.subTest(text=text):
                self.assertFalse(asked_about_timers(text))


class TimerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name, "timers.json")
        self.alerts: list[tuple[str, str]] = []

    def tearDown(self):
        self._tmp.cleanup()

    async def notify(self, cid, text):
        self.alerts.append((cid, text))

    def timers(self, listening=True):
        t = Timers(self.path, lambda: self.notify if listening else None)
        self.addCleanup(t.stop)
        return t

    async def test_a_timer_fires_in_its_own_conversation(self):
        t = self.timers()
        out = t.add("discord:1", "1 s", "pasta", by="Thea")
        self.assertRegex(out, r"^timer 1 \(pasta\) set for 1 s, ends at \d{4}$")
        t.add("discord:2", "1 hour", "laundry")
        await asyncio.sleep(1.3)
        self.assertEqual(self.alerts, [("discord:1", "⏰ Timer done: pasta (Thea)")])
        self.assertEqual(t.list("discord:1"), "no timers running")
        self.assertIn("laundry", t.list("discord:2"))
        self.assertEqual([x["label"] for x in json.loads(self.path.read_text())], ["laundry"])

    async def test_refuses_when_nothing_can_deliver_the_alert(self):
        self.assertIn("aren't available", self.timers(listening=False).add("c", "5 min"))

    async def test_list_and_cancel_by_number_label_or_all(self):
        t = self.timers()
        t.add("c", "10 min", "pasta")
        t.add("c", "20 min", "pasta sauce")
        t.add("c", "1 h", "bread")
        t.add("other", "1 h", "not mine")
        listing = t.list("c")
        self.assertEqual(listing.count("\n"), 2)
        self.assertLess(listing.index("pasta)"), listing.index("bread"))   # soonest first
        self.assertNotIn("not mine", listing)
        self.assertIn("matches 2 timers", t.cancel("c", "pasta"))
        self.assertIn("cancelled timer 3 (bread)", t.cancel("c", "bread"))
        self.assertIn("cancelled timer 1", t.cancel("c", "timer 1"))
        self.assertIn("no timer matches", t.cancel("c", "4"))              # someone else's
        self.assertIn("cancelled timer 2", t.cancel("c", "all"))
        self.assertIn("not mine", t.list("other"))

    async def test_cancelled_timer_never_fires(self):
        t = self.timers()
        t.add("c", "1 s", "eggs")
        t.cancel("c", "eggs")
        await asyncio.sleep(1.2)
        self.assertEqual(self.alerts, [])

    async def test_limits(self):
        t = self.timers()
        self.assertIn("between 1 second and 7 days", t.add("c", "8 days"))
        self.assertIn("can't read", t.add("c", "whenever"))
        for _ in range(20):
            t.add("c", "1 h")
        self.assertIn("already running", t.add("c", "1 h"))

    async def test_survives_a_restart_and_says_when_it_was_late(self):
        first = self.timers()
        first.add("c", "1 s", "soon")
        first.stop()
        data = json.loads(self.path.read_text())
        data.append({"id": 9, "cid": "c", "label": "missed", "due": time.time() - 600})
        self.path.write_text(json.dumps(data))

        second = self.timers()
        second.start()
        await asyncio.sleep(1.3)
        texts = [x[1] for x in self.alerts]
        self.assertIn("⏰ Timer done: soon", texts)
        late = next(x for x in texts if "missed" in x)
        self.assertIn("while I was offline", late)

    async def test_a_failing_alert_does_not_stop_other_timers(self):
        async def flaky(cid, text):
            if "first" in text:
                raise RuntimeError("discord down")
            self.alerts.append((cid, text))

        t = Timers(self.path, lambda: flaky)
        self.addCleanup(t.stop)
        t.add("c", "1 s", "first")
        t.add("c", "1 s", "second")
        with self.assertLogs("ha_agent.timers", "ERROR"):
            await asyncio.sleep(1.3)
        self.assertEqual(self.alerts, [("c", "⏰ Timer done: second")])


class Wiring(unittest.IsolatedAsyncioTestCase):
    async def test_model_sets_a_timer_and_the_alert_reaches_the_host(self):
        alerts = []

        async def on_timer(cid, text):
            alerts.append((cid, text))

        with tempfile.TemporaryDirectory() as d:
            agent, _, model = await make_agent(
                discover("set_timer"), calls(tool("set_timer", duration="1 s", label="tea")), say("Timer set."),
                data_dir=d, on_timer=on_timer)
            reply = await agent.chat("discord:42", "set a timer for tea", speaker="Thea", mode="general")
            self.assertEqual(reply.text, "Timer set.")
            # Timers aren't core: set_timer is only a catalog line, called directly, which loads its group.
            self.assertNotIn("set_timer", model.requests[0][1].tools)
            self.assertIn("set_timer", model.requests[1][1].tools)
            self.assertIn("timer 1 (tea) set", model.requests[2][0][-1]["content"])
            await asyncio.sleep(1.3)
            await agent.close()
        self.assertEqual(alerts, [("discord:42", "⏰ Timer done: tea (Thea)")])

    async def test_list_and_cancel_through_the_model(self):
        # list_timers takes no arguments; an empty schema once meant LangChain didn't pass the
        # runtime and the tool crashed with "missing 1 required positional argument".
        async def on_timer(cid, text):
            pass

        with tempfile.TemporaryDirectory() as d:
            agent, _, model = await make_agent(
                discover("set_timer"), calls(tool("set_timer", duration="10 min", label="pasta")), say("Set."),
                discover("list_timers"), calls(tool("list_timers")), say("10 minutes left."),
                discover("cancel_timer"), calls(tool("cancel_timer", which="pasta")), say("Cancelled."),
                data_dir=d, on_timer=on_timer)
            for q in ("pasta timer 10 min", "how long left?", "cancel the pasta"):
                await agent.chat("c", q, mode="general")
            await agent.close()
        tool_results = [messages[-1]["content"] for messages, _ in model.requests
                        if messages[-1].get("name") in ("set_timer", "list_timers", "cancel_timer")]
        self.assertIn("timer 1 (pasta)", tool_results[1])
        self.assertIn("left", tool_results[1])
        self.assertEqual(tool_results[2], "cancelled timer 1 (pasta)")

    async def test_claimed_cancel_without_a_tool_is_sent_back_once(self):
        # Live, the model answered "Pasta timer cancelled" with no tool call; the timer kept going.
        async def on_timer(cid, text):
            pass

        with tempfile.TemporaryDirectory() as d:
            agent, _, model = await make_agent(
                discover("set_timer"), calls(tool("set_timer", duration="10 min", label="pasta")), say("Set."),
                say("Pasta timer cancelled."),                          # made up
                discover("cancel_timer"), calls(tool("cancel_timer", which="pasta")), say("Cancelled for real."),
                data_dir=d, on_timer=on_timer)
            await agent.chat("c", "pasta timer 10 min", mode="general")
            reply = await agent.chat("c", "cancel the pasta timer", mode="general")
            self.assertEqual(reply.text, "Cancelled for real.")
            self.assertEqual(agent.timers.list("c"), "no timers running")
            self.assertIn("no timer tool ran", model.requests[4][0][-1]["content"])
            await agent.close()

    async def test_a_listed_timer_is_not_mistaken_for_a_made_up_claim(self):
        async def on_timer(cid, text):
            pass

        with tempfile.TemporaryDirectory() as d:
            agent, _, model = await make_agent(
                discover("list_timers"), calls(tool("list_timers")), say("Your pasta timer is still running."),
                data_dir=d, on_timer=on_timer)
            await agent.chat("c", "any timers?", mode="general")
            await agent.close()
        self.assertEqual(len(model.requests), 3)       # discovery, tool, answer

    async def test_without_on_timer_the_model_is_told_it_cannot(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _, model = await make_agent(
                discover("set_timer"), calls(tool("set_timer", duration="5 min")), say("I can't set timers here."), data_dir=d)
            await agent.chat("c", "5 minute timer", mode="general")
            await agent.close()
        self.assertIn("aren't available", model.requests[2][0][-1]["content"])


if __name__ == "__main__":
    unittest.main()
