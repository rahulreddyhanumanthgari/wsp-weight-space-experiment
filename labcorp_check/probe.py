import asyncio, sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36")
        await pg.goto("https://www.labcorp.com/test-menu/search#testfinder", wait_until="networkidle", timeout=60000)
        print("TITLE", await pg.title())
        for i in await pg.query_selector_all("input, textarea"):
            print("INPUT", await i.get_attribute("type"), await i.get_attribute("id"), await i.get_attribute("name"), await i.get_attribute("placeholder"), await i.get_attribute("aria-label"))
        await pg.screenshot(path="page.png", full_page=False)
        await b.close()
asyncio.run(main())
