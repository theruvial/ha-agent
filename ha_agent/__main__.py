"""Chat with the agent in a terminal:  python -m ha_agent"""
import asyncio

from . import MODES, HAAgent, HAError


async def ask(summary: str) -> bool:
    answer = await asyncio.to_thread(input, f"  Allow {summary}? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


async def main() -> None:
    async def timer_done(_conversation: str, text: str) -> None:
        print(f"\n  {text}\nyou> ", end="", flush=True)

    agent = HAAgent(on_timer=timer_done)
    try:
        await agent.start()
    except HAError as e:
        print(f"Can't start: {e}\n(HA address: {agent.ha.url}. Set HA_URL to change it.)")
        await agent.close()
        return
    print(f"{len(agent.catalog.entries)} actions loaded. Ctrl+C to quit.\n"
          "  /reset          forget the conversation\n"
          "  /think          toggle thinking on/off (also: /think on, /think off)\n"
          "  /think <msg>    think for just this message\n"
          f"  /mode [name]    show or switch mode ({', '.join(MODES)}); general picks automatically\n")
    try:
        while True:
            text = (await asyncio.to_thread(input, "you> ")).strip()
            if not text:
                continue
            if text == "/reset":
                agent.forget("cli")
                continue
            if text == "/mode" or text.startswith("/mode "):
                name = text[len("/mode"):].strip()
                try:
                    if name:
                        agent.set_mode("cli", name)
                    m = MODES[agent.mode("cli")]
                    print(f"  mode: {m.title}\n")
                except ValueError as e:
                    print(f"  {e}\n")
                continue
            think = None
            if text == "/think" or text in ("/think on", "/think off"):
                on = agent.set_thinking("cli", None if text == "/think" else text.endswith("on"))
                print(f"  thinking is now {'ON (smarter, slower)' if on else 'OFF (fast)'}\n")
                continue
            if text.startswith("/think "):
                think, text = True, text[len("/think "):].strip()
            r = await agent.chat("cli", text, confirm=ask, think=think)
            if r.thinking:
                print(f"\033[2m  (thinking) {r.thinking}\033[0m")
            for a in r.actions:
                print(f"  [{'ok' if a.ok else 'x'}] {a.action} {', '.join(a.targets)} {a.options or ''}")
            route = f" via {r.routed_by}" if r.routed_by else ""
            extra = ", thought" if r.thought else ""
            print(f"bot [{r.mode}{route}]> {r.text}  ({r.seconds:.1f}s, {r.tool_calls} tool calls{extra})\n")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        await agent.close()


asyncio.run(main())
