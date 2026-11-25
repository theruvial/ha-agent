"""HA client, Ollama call and web tools against tiny local aiohttp servers (no real HA, no internet)."""
import asyncio
import unittest
from unittest import mock

import aiohttp
from aiohttp import web as aweb

import helpers  # noqa: F401  (sets HA_TOKEN / sys.path)
from langchain_core.messages import HumanMessage

from ha_agent import HAAgent, HAError, LLMError, Reply, web
from ha_agent.agent import Turn
from ha_agent.ha import HAClient

SECRET = "not-a-real-token-123"


class LocalServer:
    def __init__(self, routes):
        self.app = aweb.Application()
        self.app.add_routes(routes)

    async def __aenter__(self):
        self.runner = aweb.AppRunner(self.app)
        await self.runner.setup()
        site = aweb.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        host, port = self.runner.addresses[0][:2]
        self.url = f"http://{host}:{port}"
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()


class HAClientErrors(unittest.IsolatedAsyncioTestCase):
    async def test_non_json_success_body_is_an_ha_error(self):
        async def html(_):
            return aweb.Response(text="<html>proxy login</html>", content_type="text/html")

        async with LocalServer([aweb.get("/api/states", html)]) as srv:
            ha = HAClient(srv.url, SECRET)
            with self.assertRaises(HAError):
                await ha.states()
            await ha.close()

    async def test_timeout_is_an_ha_error(self):
        async def slow(_):
            await asyncio.sleep(2)
            return aweb.json_response([])

        async with LocalServer([aweb.get("/api/states", slow)]) as srv:
            session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.2))
            ha = HAClient(srv.url, SECRET, session=session)
            with self.assertRaises(HAError):
                await ha.states()
            await session.close()

    async def test_401_message_never_contains_the_token(self):
        async def deny(_):
            return aweb.Response(status=401, text=f"bad token {SECRET}")

        async with LocalServer([aweb.get("/api/states", deny)]) as srv:
            ha = HAClient(srv.url, SECRET)
            with self.assertRaises(HAError) as cm:
                await ha.states()
            self.assertNotIn(SECRET, str(cm.exception))
            await ha.close()


class OllamaErrors(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_not_running_becomes_runtime_error(self):
        agent = HAAgent(ha_token="fake", ollama_url="http://127.0.0.1:9")   # nothing listens there
        with self.assertRaises(RuntimeError) as cm:
            await agent._invoke(agent._agent("code", False), [HumanMessage("hi")],
                                Turn(confirm=None, reply=Reply("")))
        self.assertTrue(str(cm.exception).startswith("Ollama"))
        await agent.close()

    async def test_plain_text_error_becomes_runtime_error(self):
        async def boom(_):
            return aweb.Response(status=500, text="CUDA out of memory")

        async with LocalServer([aweb.post("/api/chat", boom)]) as srv:
            agent = HAAgent(ha_token="fake", ollama_url=srv.url)
            with self.assertRaises(RuntimeError) as cm:
                await agent._invoke(agent._agent("code", False), [HumanMessage("hi")],
                                    Turn(confirm=None, reply=Reply("")))
            self.assertTrue(str(cm.exception).startswith("Ollama"))
            self.assertIn("CUDA out of memory", str(cm.exception))
            await agent.close()


class StrataServer(unittest.IsolatedAsyncioTestCase):
    """The default model server: OpenAI-compatible (Strata), chosen by a URL ending in /v1."""

    def test_default_is_strata(self):
        with mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop("HA_AGENT_LLM_URL", None)
            env.pop("OLLAMA_URL", None)
            agent = HAAgent(ha_token="fake")
        self.assertEqual(agent.llm_url, "http://127.0.0.1:8080/v1")
        self.assertTrue(agent.openai_api)
        self.assertEqual(agent.ollama_url, agent.llm_url)   # old attribute name still works

    def test_old_ollama_url_argument_still_picks_ollama(self):
        agent = HAAgent(ha_token="fake", ollama_url="http://localhost:11434")
        self.assertFalse(agent.openai_api)

    async def test_server_down_is_llm_error(self):
        agent = HAAgent(ha_token="fake", llm_url="http://127.0.0.1:9/v1")   # nothing listens there
        with self.assertRaises(LLMError) as cm:
            await agent._invoke(agent._agent("code", False), [HumanMessage("hi")],
                                Turn(confirm=None, reply=Reply("")))
        self.assertTrue(str(cm.exception).startswith("Model server"))
        await agent.close()

    async def test_server_error_is_llm_error(self):
        async def boom(_):
            return aweb.json_response({"error": {"message": "engine stopped"}}, status=500)

        async with LocalServer([aweb.post("/v1/chat/completions", boom)]) as srv:
            agent = HAAgent(ha_token="fake", llm_url=srv.url + "/v1")
            with self.assertRaises(LLMError) as cm:
                await agent._invoke(agent._agent("code", False), [HumanMessage("hi")],
                                    Turn(confirm=None, reply=Reply("")))
            self.assertIn("engine stopped", str(cm.exception))
            await agent.close()

    async def test_thinking_flag_sent_and_reasoning_kept(self):
        seen = []

        async def chat(request):
            seen.append(await request.json())
            return aweb.json_response({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "4", "reasoning_content": "2+2 is 4"}}]})

        async with LocalServer([aweb.post("/v1/chat/completions", chat)]) as srv:
            agent = HAAgent(ha_token="fake", llm_url=srv.url + "/v1")
            agent.catalog = object()   # skip HA start-up; code mode uses no HA tools
            reply = await agent.chat("c", "what's 2+2", mode="code", think=True)
            await agent.close()
        self.assertEqual(seen[0]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(reply.text, "4")
        self.assertEqual(reply.thinking, "2+2 is 4")


class OpenUrl(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_charset_does_not_crash(self):
        async def page(_):
            return aweb.Response(body=b"<html><title>T</title><p>hello</p></html>",
                                 headers={"Content-Type": "text/html; charset=no-such-charset"})

        async with LocalServer([aweb.get("/", page)]) as srv, aiohttp.ClientSession() as s:
            async def public(_):
                return True

            with mock.patch.object(web, "_public", public):
                out = await web.open_url(srv.url + "/", s)
        self.assertIn("hello", out)

    async def test_long_streamed_page_is_read_to_the_end(self):
        # aiohttp's content.read(n) stopped at the first chunk: a 135K docs page came back as 21K.
        async def page(request):
            resp = aweb.StreamResponse(headers={"Content-Type": "text/html; charset=utf-8"})
            await resp.prepare(request)
            await resp.write(b"<html><title>T</title><body><main>")
            for i in range(200):
                await resp.write(f"<p>paragraph {i} ".encode() + b"x" * 500 + b"</p>")
                await asyncio.sleep(0)
            await resp.write(b"<p>THE LAST LINE</p></main></body></html>")
            return resp

        async with LocalServer([aweb.get("/", page)]) as srv, aiohttp.ClientSession() as s:
            async def public(_):
                return True

            with mock.patch.object(web, "_public", public):
                out = await web.open_url(srv.url + "/", s, find="THE LAST LINE")
        self.assertIn("1 match(es)", out)

    async def test_local_addresses_stay_blocked(self):
        async with aiohttp.ClientSession() as s:
            for url in ("http://127.0.0.1:8123/", "http://192.168.4.229/api/states", "http://[::1]/"):
                with self.subTest(url=url):
                    self.assertTrue((await web.open_url(url, s)).startswith("error: blocked"))


class WebSearch(unittest.IsolatedAsyncioTestCase):
    async def test_missing_search_library_says_so_instead_of_try_again(self):
        with mock.patch.dict("sys.modules", {"ddgs": None}):   # None makes the import fail
            result = await web.web_search("pytorch release notes")
        self.assertIn("isn't installed", result)
        self.assertIn("Don't retry", result)
        self.assertNotIn("Try again", result)


class Calc(unittest.TestCase):
    def test_huge_results_are_an_error_not_a_crash(self):
        for expr in ("10**5000", "(10**999)*(10**999)*(10**999)*(10**999)*(10**999)",
                     "(10**1000)**1000"):
            with self.subTest(expr=expr):
                self.assertTrue(web.calc(expr).startswith("error:"), web.calc(expr))

    def test_normal_math_unchanged(self):
        self.assertEqual(web.calc("17.5 * 12 / 100"), "17.5 * 12 / 100 = 2.1")
        self.assertEqual(web.calc("2^10"), "2^10 = 1024")
        self.assertEqual(web.calc("1,234 + 1"), "1,234 + 1 = 1235")
        self.assertEqual(web.calc("1/0"), "error: division by zero")


if __name__ == "__main__":
    unittest.main()
