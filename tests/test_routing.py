"""General mode's free keyword routing: house messages go to home, everyday questions stay."""
import unittest

from helpers import FakeHA, fake_ha

from ha_agent.home import Home
from ha_agent.modes import route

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


if __name__ == "__main__":
    unittest.main()
