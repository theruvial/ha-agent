"""Date math, time zones, unit conversion and open_url paging: pure functions, no network."""
import unittest
from datetime import datetime

import helpers  # noqa: F401  (sets HA_TOKEN / sys.path)

from ha_agent import everyday as e, web
from ha_agent.modes import MODES, SEARCH_TOOLS
from ha_agent.tools import SPECS

NOW = datetime(2026, 11, 24, 14, 5)


class Dates(unittest.TestCase):
    def test_days_between_across_months(self):
        out = e.days_between("2026-01-31", "2026-03-01")
        self.assertIn("29 days", out)
        self.assertIn("1 month, 1 day", out)

    def test_age_uses_today(self):
        self.assertIn("36 years, 6 months, 7 days", e.days_between("1990-05-17", now=NOW))

    def test_reversed_dates_say_so(self):
        self.assertIn("earlier", e.days_between("2026-03-01", "2026-01-31"))

    def test_month_end_and_leap_day(self):
        self.assertEqual(e.date_add("2026-01-31", months=1), "2026-02-28 (Saturday)")
        self.assertEqual(e.date_add("2028-02-29", years=1), "2029-02-28 (Wednesday)")
        self.assertEqual(e.date_add("2026-03-01", days=-1), "2026-02-28 (Saturday)")

    def test_weekday_and_words(self):
        self.assertEqual(e.date_add("today", now=NOW), "2026-11-24 (Tuesday)")
        self.assertEqual(e.date_add("tomorrow", now=NOW), "2026-11-25 (Wednesday)")
        self.assertEqual(e.date_add("March 5th, 2027"), "2027-03-05 (Friday)")

    def test_yearless_date_is_the_next_one(self):
        # Justin's bug: "days until Jan 23" asked in November counted back to last January.
        out = e.days_between("today", "Jan 23rd", now=NOW)
        self.assertIn("From 2026-11-24 to 2027-01-23: 60 days", out)
        self.assertIn("taken as the next one, 2027-01-23", out)
        self.assertIn("60 days", e.days_between("January 23", now=NOW))   # model put it in start
        self.assertIn("to 2026-12-25: 31 days", e.days_between("today", "December 25", now=NOW))

    def test_yearless_today_and_leap_day(self):
        self.assertIn("0 days", e.days_between("today", "Nov 24", now=NOW))
        self.assertTrue(e.date_add("Feb 29", now=NOW).startswith("2028-02-29 (Tuesday)"))
        self.assertTrue(e.date_add("March 5", now=NOW).startswith("2027-03-05 (Friday)"))
        self.assertEqual(e.date_add("2026-03-05", now=NOW), "2026-03-05 (Thursday)")   # a year: no note

    def test_bad_date_is_an_error_string(self):
        self.assertTrue(e.days_between("someday").startswith("error:"))
        self.assertTrue(e.date_add("2026-01-01", years=10**9).startswith("error:"))


class TimeZones(unittest.TestCase):
    def test_cities_and_dst(self):
        self.assertEqual(e.time_in("2026-11-24 15:00", "New York", "London"),
                         "2026-11-24 1500 America/New_York = 2026-11-24 2000 Europe/London")
        # US is on daylight time on 10 March 2026, Japan never is: 16 hours apart, next day
        self.assertIn("2026-03-11 0100 Asia/Tokyo (Wednesday)", e.time_in("2026-03-10 09:00", "pacific", "tokyo"))

    def test_unknown_zone(self):
        self.assertTrue(e.time_in("now", "local", "Mars/Base").startswith("error: unknown time zone"))


class Units(unittest.TestCase):
    def test_conversions(self):
        self.assertEqual(e.convert(5, "miles", "km"), "5 miles = 8.04672 km")
        self.assertEqual(e.convert(100, "C", "F"), "100 C = 212 F")
        self.assertEqual(e.convert(0, "kelvin", "celsius"), "0 kelvin = -273.15 celsius")
        self.assertEqual(e.convert(1, "lb", "oz"), "1 lb = 16 oz")
        self.assertEqual(e.convert(1, "gallon", "quarts"), "1 gallon = 4 quarts")
        self.assertEqual(e.convert(1, "GiB", "MiB"), "1 GiB = 1024 MiB")
        self.assertEqual(e.convert(60, "mph", "km/h"), "60 mph = 96.5606 km/h")

    def test_wrong_kinds_and_currency(self):
        self.assertIn("can't convert", e.convert(3, "kg", "miles"))
        self.assertNotIn("Currency", e.convert(3, "kg", "miles"))
        self.assertIn("web_search", e.convert(1, "usd", "eur"))


class Paging(unittest.TestCase):
    TEXT = "\n".join("the secret word is zebra" if i == 700 else f"line {i} alpha" for i in range(1500))

    def test_parts_cover_everything_in_order(self):
        pages = web._pages(self.TEXT)
        self.assertGreater(len(pages), 1)
        self.assertTrue(all(len(p) <= web.PAGE_CHARS for p in pages))
        self.assertEqual("\n".join(pages), self.TEXT)

    def test_page_footer_and_range(self):
        self.assertIn("page=2", web._page(self.TEXT, 1))
        n = len(web._pages(self.TEXT))
        self.assertIn("the end", web._page(self.TEXT, n))
        self.assertTrue(web._page(self.TEXT, n + 1).startswith("error:"))
        self.assertEqual(web._page("short", 1), "short")

    def test_one_huge_line_is_split(self):
        self.assertEqual(len(web._pages("x" * (web.PAGE_CHARS * 2 + 5))), 3)

    def test_find(self):
        out = web._find(self.TEXT, "ZEBRA")
        self.assertIn("1 match(es)", out)
        self.assertIn("secret word is zebra", out)
        self.assertIn("No match", web._find(self.TEXT, "giraffe"))


class Extraction(unittest.TestCase):
    HTML = ("<html><head><title>Fan Guide</title></head><body>"
            "<nav><a href='/'>Home</a> <a href='/shop'>Shop</a></nav>"
            "<div class='cookie-banner'>We use cookies</div>"
            "<main><h1>Ceiling fans</h1><p>Run them <b>counter-clockwise</b> in summer.</p>"
            "<h2>Speeds</h2><ul><li>Low</li><li>High</li></ul></main>"
            "<footer>Copyright</footer></body></html>")

    def test_main_content_as_markdown(self):
        title, text = web._html_text(self.HTML)
        self.assertEqual(title, "Fan Guide")
        self.assertIn("# Ceiling fans", text)
        self.assertIn("Run them counter-clockwise in summer.", " ".join(text.split()).replace("**", ""))
        for chrome in ("Shop", "cookies", "Copyright"):
            self.assertNotIn(chrome, text)

    def test_without_beautifulsoup_falls_back_to_plain_text(self):
        from unittest import mock
        with mock.patch.dict("sys.modules", {"bs4": None}):   # None makes the import fail
            title, text = web._html_text(self.HTML)
        self.assertEqual(title, "Fan Guide")
        self.assertIn("counter-clockwise", text)

    def test_long_page_gets_an_outline_on_part_one(self):
        text = "\n\n".join(f"## Section {i}\n" + ("words " * 300) for i in range(12))
        first = web._page(text, 1)
        self.assertIn("Outline", first)
        self.assertIn("- Section 11 (p", first)
        self.assertNotIn("Outline", web._page(text, 2))
        self.assertIn("Section 7", web._find(text, "Section 7"))


class Wiring(unittest.TestCase):
    def test_general_has_every_new_tool(self):
        for name in ("days_between", "date_add", "time_in", "convert"):
            with self.subTest(name=name):
                self.assertIn(name, SPECS)
                self.assertIn(name, MODES["general"].tools)
                self.assertIn(name, SEARCH_TOOLS["search_assistant"])


if __name__ == "__main__":
    unittest.main()
