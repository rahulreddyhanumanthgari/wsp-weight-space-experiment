import asyncio, json, re
from playwright.async_api import async_playwright
URL = "https://www.labcorp.com/test-menu/search#testfinder"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
CASES = [("tf1", ["What is the code for a CBC without differential?", "Actually, which one includes the neutrophil-to-lymphocyte ratio?"]),
         ("tf2", ["I need a CBC with differential and reflex to peripheral smear review."]),
         ("tf3", ["Which CBC explicitly reports the NLR?"]),
         ("tf4", ["CBC"])]

async def settle(pg, before, timeout=90):
    last, same = "", 0
    for _ in range(timeout):
        await asyncio.sleep(1)
        t = await pg.inner_text("body")
        if t != before and t == last:
            same += 1
            if same >= 6: return t
        else: same = 0
        last = t
    return last

async def main():
    out = {}
    async with async_playwright() as p:
        b = await p.chromium.launch()
        for cid, qs in CASES:
            pg = await b.new_page(user_agent=UA, viewport={"width": 1280, "height": 1800})
            await pg.goto(URL, wait_until="networkidle", timeout=60000)
            try: await pg.click("#onetrust-accept-btn-handler", timeout=4000)
            except Exception: pass
            turns = []
            for i, q in enumerate(qs):
                before = await pg.inner_text("body")
                box = pg.locator("#landing-chat-input" if i == 0 else "#promptInput").first
                if not await box.is_visible(): box = pg.locator("#promptInput").first
                await box.click(); await box.fill(q); await box.press("Enter")
                after = await settle(pg, before)
                turns.append({"q": q, "page_text": after})
                await pg.screenshot(path=f"{cid}_{i}.png", full_page=True)
            out[cid] = turns
            await pg.close()
        await b.close()
    json.dump(out, open("labcorp_answers.json", "w"), indent=1)
    print("saved")
asyncio.run(main())
