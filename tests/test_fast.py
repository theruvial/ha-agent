"""The fast path (fast.py) and phrasings learned from the model (learn.py)."""
import json
import tempfile
import unittest
from pathlib import Path

import helpers
from helpers import calls, discover, say, tool

from ha_agent import fast


async def make_agent(*replies, **kwargs):
    kwargs.setdefault("fast_path", True)
    return await helpers.make_agent(*replies, **kwargs)


class Rules(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.agent, self.fake, self.model = await make_agent(data_dir=self._tmp.name)

    async def asyncTearDown(self):
        await self.agent.close()
        self._tmp.cleanup()

    def plan(self, text, last=None):
        return fast.match(text, self.agent.home, self.agent.catalog, last)

    def test_plain_commands_get_a_plan(self):
        cases = {
            "turn off the bed fan": ("use", "homeassistant.turn_off", ["switch.bedroom_bed_fan_socket"], {}),
            "Could you please turn the bed fan on?": ("use", "homeassistant.turn_on", ["switch.bedroom_bed_fan_socket"], {}),
            "bed fan off": ("use", "homeassistant.turn_off", ["switch.bedroom_bed_fan_socket"], {}),
            "toggle the strip light": ("use", "homeassistant.toggle", ["light.strip_light"], {}),
            "set the air purifier to 40%": ("use", "fan.set_percentage", ["fan.air_purifier"], {"percentage": 40}),
            "turn the roku volume down to 20 percent": ("use", "media_player.volume_set",
                                                        ["media_player.bedroom_thea_s_roku_tv"], {"volume_level": 0.2}),
            "dim the strip light to 30%": ("use", "light.turn_on", ["light.strip_light"], {"brightness_pct": 30}),
            "run my goodnight script": ("use", "script.goodnight", [], {}),
        }
        for text, (kind, action, targets, options) in cases.items():
            with self.subTest(text=text):
                p = self.plan(text)
                self.assertIsNotNone(p)
                self.assertEqual((p.kind, p.action, p.targets, p.options), (kind, action, targets, options))

    def test_questions_timers_and_sums_get_a_plan(self):
        cases = {
            "is the bedroom light on?": "status", "what's the temperature in the bedroom?": "measure",
            "set a timer for 10 minutes for the pasta": "timer_set", "10 minute timer": "timer_set",
            "what timers are running?": "timer_list", "cancel the pasta timer": "timer_cancel",
            "cancel timer 2": "timer_cancel", "what's 17.5% of 2340?": "calc", "what's 2+2": "calc",
        }
        for text, kind in cases.items():
            with self.subTest(text=text):
                p = self.plan(text)
                self.assertIsNotNone(p)
                self.assertEqual(p.kind, kind)
        p = self.plan("set a timer for 10 minutes for the pasta")
        self.assertEqual((p.duration, p.label), ("10 minutes", "pasta"))

    def test_temperature_asked_many_ways(self):
        # Live: "what the temperature in the bedroom" (no 's) missed and took the model 142 s.
        for text in ["what the temperature in the bedroom", "whats the temp in the bedroom?",
                     "temperature in the bedroom", "how warm is the bedroom", "how warm is it in the bedroom?",
                     "bedroom temperature?", "what's the bedroom's temperature"]:
            with self.subTest(text=text):
                p = self.plan(text)
                self.assertIsNotNone(p)
                self.assertEqual((p.kind, p.targets), ("measure", ["sensor.bedroom_temperature"]))
        for text in ["set the bedroom temperature", "what is the temperature", "what the heck is going on"]:
            with self.subTest(text=text):
                self.assertIsNone(self.plan(text))

    def test_pronouns_use_the_last_device(self):
        p = self.plan("turn it back on", last=["switch.bedroom_bed_fan_socket"])
        self.assertEqual((p.action, p.targets), ("homeassistant.turn_on", ["switch.bedroom_bed_fan_socket"]))
        self.assertIsNone(self.plan("turn it back on"))   # nothing to point back to

    def test_anything_unclear_is_left_to_the_model(self):
        for text in ["turn off the fan unless it's hot", "turn off the bed fan and the strip light",
                     "make the strip light red", "restart home assistant", "unlock the front door",
                     "open the garage door", "turn on the garage door", "what are your capabilities",
                     "turn off the living room lights", "make the purifier quieter",
                     "how many days from 2026-01-01 to 2026-03-01?", "what's the capital of France?",
                     "set the purifier to 140%", "set a timer for the pasta", "2026", "is anything on?",
                     "turn off the lights tomorrow", "bedroom to 40%"]:
            with self.subTest(text=text):
                self.assertIsNone(self.plan(text))


class FastReplies(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    async def asyncTearDown(self):
        self._tmp.cleanup()

    async def test_a_plain_command_skips_the_model(self):
        agent, fake, model = await make_agent(data_dir=self._tmp.name)
        r = await agent.chat("c", "turn off the bed fan")
        self.assertEqual((r.routed_by, r.mode, r.tool_calls), ("fast", "general", 1))
        self.assertEqual(r.text, "Done, Bed Fan Socket is off.")
        self.assertEqual(fake.calls, [("homeassistant.turn_off", ["switch.bedroom_bed_fan_socket"], {})])
        self.assertEqual(model.requests, [])
        self.assertEqual([a.entity_ids for a in r.actions], [["switch.bedroom_bed_fan_socket"]])
        # It's in the history, so the model can follow up on it.
        await agent.chat("c", "why did you do that")
        sent = [m["content"] for m in model.requests[0][0] if m["role"] != "system"]
        self.assertEqual(sent[:2], ["turn off the bed fan", "Done, Bed Fan Socket is off."])
        await agent.close()

    async def test_follow_up_after_a_model_action_is_fast(self):
        agent, fake, model = await make_agent(
            discover("use", action="homeassistant.turn_off"),
            calls(tool("use", action="homeassistant.turn_off", target="bed fan")), say("Off."),
            data_dir=self._tmp.name)
        await agent.chat("c", "kill the fan by the bed")
        r = await agent.chat("c", "turn it back on")
        self.assertEqual(r.routed_by, "fast")
        self.assertEqual(fake.calls[-1], ("homeassistant.turn_on", ["switch.bedroom_bed_fan_socket"], {}))
        await agent.close()

    async def test_answers_without_touching_anything(self):
        agent, fake, model = await make_agent(data_dir=self._tmp.name)
        agent.on_timer = lambda cid, text: None
        replies = {
            "is the bedroom light on?": "Yes, Bedroom Lights is on (brightness 78%).",
            "what's the temperature in the bedroom?": "Bedroom Temperature is 21.5 °C.",
            "what's 17.5% of 2340?": "17.5% of 2340 = **409.5**",
            "what timers are running?": "No timers are running.",
        }
        for text, want in replies.items():
            with self.subTest(text=text):
                r = await agent.chat("c", text)
                self.assertEqual((r.routed_by, r.text), ("fast", want))
        self.assertEqual((fake.calls, model.requests), ([], []))
        await agent.close()

    async def test_timers_set_and_cancel(self):
        agent, fake, model = await make_agent(data_dir=self._tmp.name)
        agent.on_timer = lambda cid, text: None
        r = await agent.chat("c", "set a timer for 10 minutes for the pasta")
        self.assertTrue(r.text.startswith("Timer 1 (pasta) set for 10 min"), r.text)
        r = await agent.chat("c", "cancel the timer")   # only one running: that one
        self.assertEqual(r.text, "Cancelled timer 1 (pasta).")
        self.assertEqual(model.requests, [])
        await agent.close()

    async def test_without_timers_the_model_explains(self):
        agent, fake, model = await make_agent(say("I can't do that here."), data_dir=self._tmp.name)
        r = await agent.chat("c", "set a timer for 10 minutes")   # no on_timer: add() refuses
        self.assertEqual((r.routed_by, r.text), ("", "I can't do that here."))
        await agent.close()

    async def test_a_failing_call_goes_to_the_model(self):
        agent, fake, model = await make_agent(say("Home Assistant didn't take it."), data_dir=self._tmp.name)

        async def broken(*a, **k):
            from ha_agent import HAError
            raise HAError("fake failure")
        fake.call = broken
        r = await agent.chat("c", "turn off the bed fan")
        self.assertEqual((r.routed_by, r.text), ("", "Home Assistant didn't take it."))
        self.assertEqual(r.actions, [])   # the failed fast attempt isn't reported as the model's
        await agent.close()

    async def test_it_can_be_turned_off(self):
        agent, fake, model = await make_agent(say("ok"), data_dir=self._tmp.name, fast_path=False)
        r = await agent.chat("c", "turn off the bed fan")
        self.assertEqual(r.routed_by, "")
        self.assertEqual(len(model.requests), 1)
        await agent.close()


def kill(target="bed fan"):
    return [discover("use", action="homeassistant.turn_off"), calls(tool("use", action="homeassistant.turn_off", target=target)), say("Off.")]


class Learning(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    async def asyncTearDown(self):
        self._tmp.cleanup()

    async def test_a_phrasing_is_learned_after_two_matching_runs(self):
        agent, fake, model = await make_agent(*kill(), *kill(), data_dir=self._tmp.name)
        await agent.chat("a", "kill the bed fan")
        self.assertEqual(agent.learned(), [{"pattern": "kill {device}", "action": "homeassistant.turn_off",
                                            "count": 1, "promoted": False, "seen": agent.learned()[0]["seen"]}])
        await agent.chat("b", "kill the bed fan")
        self.assertTrue(agent.learned()[0]["promoted"])
        self.assertEqual(len(model.requests), 6)
        # Third time: no model, and it fits other devices too.
        r = await agent.chat("c", "kill the strip light")
        self.assertEqual((r.routed_by, r.text), ("learned", "Done, Strip Light is off."))
        self.assertEqual(fake.calls[-1], ("homeassistant.turn_off", ["light.strip_light"], {}))
        self.assertEqual(len(model.requests), 6)
        await agent.close()
        # Saved: a new agent on the same folder knows it.
        again, fake2, model2 = await make_agent(data_dir=self._tmp.name)
        r = await again.chat("d", "kill my bed fan")
        self.assertEqual(r.routed_by, "learned")
        self.assertEqual(model2.requests, [])
        await again.close()

    async def test_numbers_in_the_message_become_a_slot(self):
        crank = lambda n: [discover("use", action="fan.set_percentage"),
                 calls(tool("use", action="fan.set_percentage", target="air purifier",
                                      options={"percentage": n})), say("Set.")]
        agent, fake, model = await make_agent(*crank(70), *crank(30), data_dir=self._tmp.name)
        await agent.chat("a", "crank the air purifier up to 70")
        await agent.chat("b", "crank the air purifier up to 30")
        self.assertEqual([(l["pattern"], l["promoted"]) for l in agent.learned()],
                         [("crank {device} up to {n}", True)])
        r = await agent.chat("c", "crank the air purifier up to 55")
        self.assertEqual(r.routed_by, "learned")
        self.assertEqual(fake.calls[-1], ("fan.set_percentage", ["fan.air_purifier"], {"percentage": 55}))
        await agent.close()

    async def test_disagreeing_runs_start_the_count_again(self):
        toggle = [discover("use", action="homeassistant.toggle"),
                 calls(tool("use", action="homeassistant.toggle", target="bed fan")), say("Toggled.")]
        agent, fake, model = await make_agent(*kill(), *toggle, data_dir=self._tmp.name)
        await agent.chat("a", "kill the bed fan")
        await agent.chat("b", "kill the bed fan")
        self.assertEqual([(l["action"], l["count"]) for l in agent.learned()], [("homeassistant.toggle", 1)])
        await agent.close()

    async def test_what_must_not_be_learned(self):
        quieter = [discover("use", action="fan.set_percentage"),
                 calls(tool("use", action="fan.set_percentage", target="air purifier",
                              options={"percentage": 20})), say("Quieter.")]
        restart = [discover("use", action="homeassistant.restart"),
                 calls(tool("use", action="homeassistant.restart")), say("Not done.")]
        unlock = [discover("use", action="lock.unlock"),
                 calls(tool("use", action="lock.unlock", target="front door")), say("Unlocked.")]
        two = [discover("use", action="homeassistant.turn_off"),
                 calls(tool("use", action="homeassistant.turn_off", target="bed fan"),
                     tool("use", action="homeassistant.turn_off", target="strip light")), say("Both off.")]
        agent, fake, model = await make_agent(*quieter, *kill(), *restart, *unlock, *two,
                                              data_dir=self._tmp.name)
        allow = lambda summary: _true()
        await agent.chat("a", "make the purifier quieter")    # 20 came from its state, not the message
        await agent.chat("b", "kill it")                       # points back
        await agent.chat("c", "reboot the house brain", confirm=allow)   # risky
        await agent.chat("d", "let me in the front door", confirm=allow)  # lock
        await agent.chat("e", "lights out for the fan by the bed")        # two actions
        self.assertEqual(agent.learned(), [])
        await agent.close()

    async def test_a_correction_drops_the_phrasing(self):
        agent, fake, model = await make_agent(*kill(), *kill(), say("Sorry, which one?"),
                                              data_dir=self._tmp.name)
        await agent.chat("a", "kill the bed fan")
        await agent.chat("a", "kill the bed fan")
        r = await agent.chat("a", "kill the strip light")
        self.assertEqual(r.routed_by, "learned")
        await agent.chat("a", "no, I meant dim it")
        self.assertEqual(agent.learned(), [])
        await agent.close()

    async def test_unlearn_and_the_file(self):
        agent, fake, model = await make_agent(*kill(), data_dir=self._tmp.name)
        await agent.chat("a", "kill the bed fan")
        data = json.loads((Path(self._tmp.name) / "learned.json").read_text(encoding="utf-8"))
        self.assertEqual(list(data["patterns"]), ["kill {device}"])
        self.assertTrue(agent.unlearn("kill {device}"))
        self.assertFalse(agent.unlearn("kill {device}"))
        self.assertEqual(agent.learned(), [])
        await agent.close()

    async def test_learning_can_be_turned_off(self):
        agent, fake, model = await make_agent(*kill(), data_dir=self._tmp.name, learn_phrases=False)
        await agent.chat("a", "kill the bed fan")
        self.assertEqual(agent.learned(), [])
        await agent.close()


async def _true():
    return True


if __name__ == "__main__":
    unittest.main()
