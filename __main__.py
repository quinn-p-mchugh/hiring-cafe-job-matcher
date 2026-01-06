import asyncio
import json
import logging
import polars as pl

from dotenv import load_dotenv
from os import environ
from pathlib import Path
from playwright.async_api import async_playwright
from openrouter import OpenRouter

load_dotenv()

# --- CONFIG ---
API_KEY = environ.get("OPENROUTER_API_KEY")
RESUME = environ.get("RESUME_TEXT")
MODEL = "minimax/minimax-m2"
STATE_FILE = "state.json"
TRACKER_URL = "https://hiring.cafe/myhiringcafe/tracker"
CONCURRENCY_LIMIT = asyncio.Semaphore(5)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

async def scroll_to_bottom(page):
    """Scrolls the page until all lazy-loaded cards are present."""
    logger.info("Scrolling to load all saved jobs...")
    previous_count = 0
    while True:
        # Count current visible cards
        cards = page.locator('div.relative.bg-white.rounded-xl.border')
        current_count = await cards.count()
        
        if current_count == previous_count:
            # If count hasn't changed, we likely reached the end
            break
            
        previous_count = current_count
        # Scroll the last card into view to trigger lazy loading
        await cards.last.scroll_into_view_if_needed()
        # Wait for potential network requests and DOM updates
        await page.wait_for_timeout(2000) 
    
    logger.info(f"Finished scrolling. Total jobs loaded: {previous_count}")

async def analyze_job(client, job, resume):
    async with CONCURRENCY_LIMIT:
        prompt = (f"Rank this job (0-100) vs resume. Return JSON: {{'score': int, 'reason': str}}\n\n"
                  f"RESUME: {resume}\nJOB: {job['title']}\n{job['description']}")
        try:
            resp = await client.chat.send_async(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            data = json.loads(resp.choices[0].message.content)
            return {**job, "match_score": data.get("score", 0), "reason": data.get("reason", "")}
        except Exception as e:
            return {**job, "match_score": 0, "reason": f"AI Error: {e}"}

async def scrape_jobs(page):
    results = []
    seen_ids = set()
    
    # Target the main card container
    card_selector = 'div.relative.bg-white.rounded-xl.border'
    card_locator = page.locator(card_selector)
    count = await card_locator.count()
    
    logger.info(f"Ready to scrape {count} jobs...")

    for i in range(count):
        try:
            card = card_locator.nth(i)
            await card.scroll_into_view_if_needed()
            
            # 1. Calculate the exact center coordinates
            box = await card.bounding_box()
            if not box:
                continue

            # Calculation: Center = Top-Left + (Dimension / 2)
            center_x = box['x'] + (box['width'] / 2)
            center_y = box['y'] + (box['height'] / 2)

            # 2. Extract title for deduplication
            title_el = card.locator("span.font-bold.text-start")
            job_title = (await title_el.inner_text()).strip()

            if job_title in seen_ids:
                continue

            # 3. Move and Click Center
            await page.mouse.move(center_x, center_y)
            await asyncio.sleep(0.3) # Wait for 'zoom-in' overlay to hydrate
            await page.mouse.click(center_x, center_y)

            # 4. Wait for Dialog with a generous timeout
            dialog = page.locator('div[role="dialog"]')
            try:
                await dialog.wait_for(state="visible", timeout=7000)
            except:
                # Fallback: if click missed, try hitting Enter
                await page.keyboard.press("Enter")
                await dialog.wait_for(state="visible", timeout=3000)

            # 5. Extract Full Info from Modal
            description = await dialog.locator('article.prose').inner_text()
            
            results.append({
                "title": job_title,
                "description": description.strip()
            })
            seen_ids.add(job_title)
            logger.info(f"[{len(results)}] Scraped: {job_title}")

            # 6. Reliable Close
            close_btn = dialog.locator('header button:has(svg path[d^="M6 18"])')
            await close_btn.click()
            await dialog.wait_for(state="hidden")
            await asyncio.sleep(0.5)

        except Exception as e:
            logger.warning(f"Could not open job {i}: {e}")
            await page.keyboard.press("Escape")
            await asyncio.sleep(1)
            
    return results

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            storage_state=STATE_FILE if Path(STATE_FILE).exists() else None
        )
        page = await context.new_page()
        
        await page.goto(TRACKER_URL)

        # Handle login gate
        dashboard_text = page.get_by_text("Your saved jobs")
        if not await dashboard_text.is_visible():
            logger.info("Waiting for manual login...")
            await dashboard_text.wait_for(state="visible", timeout=0)
            await context.storage_state(path=STATE_FILE)

        # 1. Trigger Lazy Loading
        await scroll_to_bottom(page)
        
        # 2. Scrape the full list
        valid_jobs = await scrape_jobs(page)
        await browser.close()

        if not valid_jobs:
            return logger.info("No jobs found.")

        # 3. Analyze with AI
        async with OpenRouter(api_key=API_KEY) as ai_client:
            tasks = [analyze_job(ai_client, job, RESUME) for job in valid_jobs]
            ranked = await asyncio.gather(*tasks)

        df = pl.DataFrame(ranked).sort("match_score", descending=True)
        df.write_csv("full_job_rankings.csv")
        logger.info(f"Ranked {len(ranked)} jobs. Check full_job_rankings.csv")

if __name__ == "__main__":
    asyncio.run(main())