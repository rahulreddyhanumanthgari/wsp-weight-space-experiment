import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
        await pg.goto("https://www.labcorp.com/test-menu/search#testfinder", wait_until="networkidle", timeout=60000)
        try: await pg.click("#onetrust-accept-btn-handler", timeout=4000)
        except Exception: pass
        box = pg.locator("#landing-chat-input").first
        await box.click(); await box.fill("I need a complete blood count with differential."); await box.press("Enter")
        await asyncio.sleep(75)
        await pg.screenshot(path="n7_retry.png", full_page=True)
        seen = set()
        for fr in pg.frames:
            for a in await fr.locator("a").all():
                h = await a.get_attribute("href") or ""
                if "/tests/" in h and h not in seen:
                    seen.add(h); print(h, "|", (await a.inner_text()).strip()[:90])
        await b.close()
asyncio.run(main())
