"""General mode's free keyword routing: house messages go to home, everyday questions stay."""
import unittest

from helpers import FakeHA, fake_ha

from ha_agent.home import Home
from ha_agent.modes import asked_about_devices, claims_device_action, route

# Read-only entities every real Home Assistant has, named the way HA names them.
EVERYDAY_NAMED = [
    fake_ha.st("update.home_assistant_core_update", "off", "Home Assistant Core Update"),
    fake_ha.st("sensor.current_version", "2026.11.3", "Current Version"),
    fake_ha.st("sensor.latest_version", "2026.11.3", "Latest Version"),
    fake_ha.st("weather.forecast_home", "sunny", "Forecast Home"),
    fake_ha.st("sensor.phone_next_alarm", "unknown", "Phone Next Alarm"),
    fake_ha.st("person.thea", "home", "Thea"),
]


class KeywordRouting(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        fake = FakeHA()
        fake.states_list += EVERYDAY_NAMED
        self.home = Home(fake)
        await self.home.refresh(force=True)
        self.words = self.home.device_words()

    def test_sensor_and_update_names_are_not_house_words(self):
        for w in ("latest", "version", "forecast", "alarm", "core", "thea"):
            self.assertNotIn(w, self.words)
        for w in ("fan", "roku", "strip", "bedroom"):
            self.assertIn(w, self.words)

    def test_everyday_questions_are_left_to_general(self):
        for q in ["tell me what's new in the latest version of pytorch",
                  "what is the capital of France?", "who is the president",
                  "is the moon bigger than mercury", "set the record straight: who won in 2022",
                  "what's the forecast for Tokyo", "what's the latest news"]:
            with self.subTest(q=q):
                self.assertNotEqual(route(q, self.words), "home")

    def test_house_messages_still_go_home(self):
        for q in ["turn off the bed fan", "is the strip light on", "set the roku volume to 20",
                  "dim the bedroom lights", "turn it back on", "how warm is it in the bedroom"]:
            with self.subTest(q=q):
                self.assertEqual(route(q, self.words), "home")


class ActionClaims(unittest.TestCase):
    """General mode has no device tools: a reply saying it changed something is made up."""

    def test_claims(self):
        for text in ("Sorry about that! I'll turn the lights back on for you.",
                     "I've switched the fan off.", "Done, I turned off the TV.",
                     "Let me dim the bedroom lights.", "I'm turning the heater on now.",
                     "I will set the thermostat to 21.",
                     # no "I": what Qwen actually tends to write
                     "Bed fan is now on!", "Turned on the bed fan.", "Done, the bed fan's on now.",
                     "The bed fan has been switched on.", "Okay, switched off the TV.", "Done!"):
            with self.subTest(text=text):
                self.assertTrue(claims_device_action(text))

    def test_not_claims(self):
        for text in ("Want me to turn the lights on?", "Should I switch the fan off?",
                     "You can turn them off from the Home Assistant app.",
                     "If you'd like, I can turn the lights on.",
                     "Smart bulbs turn off when the switch is flipped.",
                     "Paris is the capital of France.", "I'll look that up.", "",
                     "You turned it off yesterday.", "Fans are usually off in winter.",
                     "Is the bed fan on now?", "Set a reminder in your phone's clock app.",
                     "Done reading? Here's a summary."):
            with self.subTest(text=text):
                self.assertFalse(claims_device_action(text))


class DeviceGate(unittest.TestCase):
    """The claim check only runs when the user's message could be asking for a device change."""
    WORDS = {"bedroom", "roku", "purifier", "strip"}

    def test_device_requests_open_the_gate(self):
        for text in ("turn off the bed fan", "it's too dark in here", "put them back on", "kill it",
                     "lights out", "the roku please", "yes", "do it", "go ahead",
                     "can you make the bedroom cosier", "fan off!"):
            with self.subTest(text=text):
                self.assertTrue(asked_about_devices(text, self.WORDS))

    def test_other_messages_keep_it_shut(self):
        for text in ("what are your capabilities", "what can you do?", "what's the capital of France?",
                     "give me a quick dinner idea", "how many days until christmas", ""):
            with self.subTest(text=text):
                self.assertFalse(asked_about_devices(text, self.WORDS))

    def test_capability_lists_trip_the_reply_check(self):
        # Why the gate exists: describing what it can do reads like a claim.
        self.assertTrue(claims_device_action("I turn lights on and off, set the thermostat and more."))


if __name__ == "__main__":
    unittest.main()
