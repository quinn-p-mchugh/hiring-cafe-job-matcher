import asyncio
import json
import logging
import polars as pl
from typing import Any, Dict, List, Tuple, Optional

from dotenv import load_dotenv
from os import environ
from pathlib import Path
from playwright.async_api import async_playwright, Page, Locator
from openrouter import OpenRouter

load_dotenv()

# --- CONFIG ---
API_KEY = environ.get("OPENROUTER_API_KEY")
RESUME = environ.get("RESUME_TEXT")
MODEL = "minimax/minimax-m2"
STATE_FILE = "state.json"
TRACKER_URL = "https://hiring.cafe/myhiringcafe/tracker"
CONCURRENCY_LIMIT = asyncio.Semaphore(5)
# When true, start enrichment tasks as jobs are scraped (streaming). Default: False
STREAM_ENRICH = environ.get("STREAM_ENRICH", "False").lower() in ("1", "true", "yes")

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

async def analyze_job(client: Any, job: Dict[str, Any], resume: str) -> Dict[str, Any]:
    """Score a job against the resume using the AI model.

    Args:
        client: OpenRouter client instance.
        job: Job dict with at least `title` and `description`.
        resume: Resume text to compare against.

    Returns:
        A dict containing the original job fields plus `match_score` and `reason`.
    """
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


async def enrich_job(client: Any, job: Dict[str, Any]) -> Dict[str, Any]:
    """Ask the AI to enrich a single job. Returns a dict of augmentation fields.

    Always returns a dict (never raises) so callers can merge safely.

    Args:
        client: OpenRouter client instance.
        job: Job dict with `title` and `description`.

    Returns:
        A dict with normalized enrichment keys for dataframe insertion.
    """
    async with CONCURRENCY_LIMIT:
        prompt = (
            "Extract structured enrichment from this job. Return JSON with keys: "
            "'summary' (one-sentence), 'skills' (list of strings), 'seniority' (string), 'tags' (list of strings)." 
            f"\n\nJOB TITLE: {job.get('title','')}\nJOB DESCRIPTION: {job.get('description','')}\n\n"
            "Return ONLY JSON."
        )
        try:
            resp = await client.chat.send_async(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            content = resp.choices[0].message.content
            data = json.loads(content)

            # Normalize fields for dataframe friendliness
            summary = data.get("summary", "")
            skills = data.get("skills", []) or []
            seniority = data.get("seniority", "")
            tags = data.get("tags", []) or []

            # Ensure simple serializable types
            if not isinstance(skills, list):
                skills = [skills] if skills else []
            if not isinstance(tags, list):
                tags = [tags] if tags else []

            return {
                "ai_summary": summary,
                "ai_skills": "; ".join(map(str, skills)),
                "ai_seniority": seniority,
                "ai_tags": "; ".join(map(str, tags)),
                "ai_enrich_error": ""
            }
        except Exception as e:
            return {"ai_summary": "", "ai_skills": "", "ai_seniority": "", "ai_tags": "", "ai_enrich_error": str(e)}

async def _build_visible_preview(cards: Locator) -> List[Tuple[int, str, str]]:
    """Return a preview list of visible cards as (index, title, company).

    Args:
        cards: Playwright Locator for the card list.

    Returns:
        A list of tuples (index, title, company) for visible cards.
    """
    preview: List[Tuple[int, str, str]] = []
    count = await cards.count()
    for i in range(count):
        c = cards.nth(i)
        try:
            t = (await c.locator("span.font-bold.text-start").inner_text()).strip()
        except Exception:
            t = ""
        try:
            comp = (await c.locator("div.flex.mb-4 span.line-clamp-3.font-light span.font-bold").inner_text()).strip()
            comp = comp.rstrip(":").strip()
        except Exception:
            try:
                comp = (await c.locator("span.line-clamp-3.font-light span.font-bold").inner_text()).strip()
                comp = comp.rstrip(":").strip()
            except Exception:
                comp = ""
        if t or comp:
            preview.append((i, t, comp))
    return preview

async def _log_preview(preview: List[Tuple[int, str, str]], count: int) -> None:
    """Log a human-readable preview of visible cards.

    Args:
        preview: List of (index, title, company) tuples.
        count: Total visible card count.
    """
    if preview:
        preview_lines = [f"[{idx}] {title} — {company}" for idx, title, company in preview]
        logger.info("Visible cards preview (%d):\n%s", len(preview_lines), "\n".join(preview_lines))
    else:
        logger.info("No visible card titles/companies found in preview (count=%d)", count)

async def _click_card(page: Page, card: Locator) -> bool:
    """Click a job card reliably using multiple fallbacks.

    Tries: scroll_into_view -> force click -> coordinate click -> normal click.

    Returns:
        True if click likely succeeded, False otherwise.
    """
    try:
        await card.scroll_into_view_if_needed()
        box = await card.bounding_box()
        if box:
            cx = box["x"] + box["width"] / 2
            cy = box["y"] + box["height"] / 2
            await page.mouse.move(cx, cy)
            await asyncio.sleep(0.2)
            await page.mouse.click(cx, cy)
            return True
    except Exception:
        return False

async def _wait_for_dialog(page: Page, timeout: int = 3000) -> Optional[Locator]:
    """Wait for the details dialog to appear and return its Locator.

    Args:
        page: Playwright Page instance.
        timeout: Timeout in milliseconds to wait for the dialog.

    Returns:
        The dialog Locator if visible, otherwise None.
    """
    dialog = page.locator('div[role="dialog"]')
    try:
        await dialog.wait_for(state="visible", timeout=timeout)
        return dialog
    except Exception:
        return None

async def _extract_description(dialog: Locator) -> str:
    """Extract and return the job description text from an open dialog."""
    try:
        return (await dialog.locator('article.prose').inner_text()).strip()
    except Exception:
        return ""

async def _close_dialog(page: Page, dialog: Locator) -> None:
    """Close the job detail dialog reliably."""
    try:
        close_btn = dialog.locator('header button:has(svg path[d^="M6 18"])')
        await close_btn.click()
        await dialog.wait_for(state="hidden", timeout=3000)
    except Exception:
        try:
            await page.keyboard.press("Escape")
        except Exception:
            await asyncio.sleep(0.1)

async def process_saved_jobs(page: Page, max_idle_scrolls: int = 3, ai_client: Any = None, stream_enrich: bool = False) -> List[Dict[str, Any]]:
    """Iteratively process saved job cards from the page.

    This function scrolls through visible job cards, opens each job modal,
    extracts the title and description, and optionally starts enrichment
    tasks as futures attached to each job dict under the `_enrich_future` key.

    Args:
        page: Playwright Page instance.
        max_idle_scrolls: Number of scroll iterations without new jobs before stopping.
        ai_client: Optional OpenRouter client to start streaming enrichment tasks.
        stream_enrich: If True, start enrichment tasks as jobs are scraped.

    Returns:
        A list of job dicts with keys `title`, `description`, and optionally `_enrich_future`.
    """
    results = []
    seen_titles = set()
    idle = 0

    card_selector = 'div.relative.bg-white.rounded-xl.border'

    logger.info("Beginning iterative saved-jobs processing")

    while True:
        cards = page.locator(card_selector)
        count = await cards.count()
        found_new = False
        # Build and log a quick preview (title, company) of the visible card range
        preview = await _build_visible_preview(cards)
        await _log_preview(preview, count)

        for i in range(count):
            card = cards.nth(i)
            title_el = card.locator("span.font-bold.text-start")
            try:
                title = (await title_el.inner_text()).strip()
            except Exception:
                continue

            if not title or title in seen_titles:
                continue

            found_new = True

            # Click the card and wait for the dialog
            clicked = await _click_card(page, card)
            if not clicked:
                logger.warning("Failed to click card '%s'", title)
                continue

            dialog = await _wait_for_dialog(page, timeout=3000)
            if dialog is None:
                logger.warning("Dialog did not appear for '%s'", title)
                continue

            description = await _extract_description(dialog)

            job = {"title": title, "description": description}
            results.append(job)
            # Optionally start enrichment in background as we scrape
            if stream_enrich and ai_client is not None:
                try:
                    job["_enrich_future"] = asyncio.create_task(enrich_job(ai_client, job))
                except Exception as e:
                    logger.warning("Failed to start enrich task for '%s': %s", title, e)
            seen_titles.add(title)
            logger.info(f"[{len(results)}] Scraped: {title}")

            # Close modal reliably
            try:
                close_btn = dialog.locator('header button:has(svg path[d^="M6 18"])')
                await close_btn.click()
                await dialog.wait_for(state="hidden", timeout=3000)
            except Exception:
                await page.keyboard.press("Escape")
                await asyncio.sleep(0.3)

            await asyncio.sleep(0.5)

        if found_new:
            idle = 0
        else:
            idle += 1

        if idle >= max_idle_scrolls:
            logger.info("No new jobs found after %d attempts, stopping.", max_idle_scrolls)
            break

        # Trigger lazy-load for additional cards by scrolling the last visible card
        if count > 0:
            try:
                await cards.nth(count - 1).scroll_into_view_if_needed()
            except Exception:
                pass

        await page.wait_for_timeout(1000)

    return results


def _normalize_exception(e: Any) -> str:
    """Return a short string representation for an exception-like value."""
    try:
        return str(e)
    except Exception:
        return repr(e)


def _merge_ai_results(analysis_results: List[Any], enrich_by_index: Dict[int, Any], valid_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge analysis and enrichment results into a single per-job dict list.

    Args:
        analysis_results: List of analysis results or exceptions matching job order.
        enrich_by_index: Mapping from job index to enrichment result or exception.
        valid_jobs: Original list of scraped job dicts.

    Returns:
        A list of merged job dicts ready for DataFrame construction.
    """
    merged: List[Dict[str, Any]] = []
    for i in range(len(valid_jobs)):
        a = analysis_results[i] if i < len(analysis_results) else None
        e = enrich_by_index.get(i)

        job: Dict[str, Any] = {}
        if isinstance(a, dict):
            job.update(a)
        else:
            job.update({
                "title": valid_jobs[i].get("title", ""),
                "description": valid_jobs[i].get("description", ""),
                "match_score": 0,
                "reason": f"Analysis error: {_normalize_exception(a)}",
            })

        if isinstance(e, dict):
            job.update(e)
        elif e is None:
            job.update({"ai_summary": "", "ai_skills": "", "ai_seniority": "", "ai_tags": "", "ai_enrich_error": ""})
        else:
            job.update({"ai_summary": "", "ai_skills": "", "ai_seniority": "", "ai_tags": "", "ai_enrich_error": f"Enrich error: {_normalize_exception(e)}"})

        merged.append(job)
    return merged

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            storage_state=STATE_FILE if Path(STATE_FILE).exists() else None
        )
        page = await context.new_page()
        
        await page.goto(TRACKER_URL)
        await page.wait_for_load_state("networkidle")

        # Handle login gate
        login_page_text = page.get_by_text("Log in to view")
        if await login_page_text.is_visible():
            logger.info("Waiting for manual login...")
            saved_jobs_text = page.get_by_text("Your saved jobs (")
            while True:
                try:
                    if await saved_jobs_text.is_visible():
                        break
                except Exception:
                    pass

                if page.url == "https://hiring.cafe/":
                    logger.info("Redirected to home page, navigating back to tracker...")
                    await page.goto(TRACKER_URL)
                    await saved_jobs_text.wait_for(state="visible", timeout=15000)
                    break

                await asyncio.sleep(0.5)

            await context.storage_state(path=STATE_FILE)
        
        # 2. Scrape the full list
        # Open the AI client early so we can optionally start enrichment tasks while scraping.
        async with OpenRouter(api_key=API_KEY) as ai_client:
            valid_jobs = await process_saved_jobs(page, ai_client=ai_client if STREAM_ENRICH else None, stream_enrich=STREAM_ENRICH)

            await browser.close()

            if not valid_jobs:
                return logger.info("No jobs found.")

            # Analysis tasks (match scoring) - run for every job
            analysis_tasks = [analyze_job(ai_client, job, RESUME) for job in valid_jobs]

            # Enrichment: either collect futures started during scraping, or start them now
            if STREAM_ENRICH:
                # map job index -> future for any started enrichment tasks
                future_map = {}
                future_list = []
                for idx, job in enumerate(valid_jobs):
                    if "_enrich_future" in job:
                        future_map[idx] = job.pop("_enrich_future")
                        future_list.append(future_map[idx])

                if future_list:
                    enrich_raw = await asyncio.gather(*future_list, return_exceptions=True)
                    # Map results back to job index
                    enrich_by_index = {idx: res for idx, res in zip(future_map.keys(), enrich_raw)}
                else:
                    enrich_by_index = {}
            else:
                enrich_tasks = [enrich_job(ai_client, job) for job in valid_jobs]
                enrich_raw = await asyncio.gather(*enrich_tasks, return_exceptions=True)
                enrich_by_index = {i: res for i, res in enumerate(enrich_raw)}

            analysis_results = await asyncio.gather(*analysis_tasks, return_exceptions=True)

        # Merge AI analysis and enrichment results into final job dicts
        merged = _merge_ai_results(analysis_results, enrich_by_index, valid_jobs)
        ranked = merged
        df = pl.DataFrame(ranked).sort("match_score", descending=True)
        df.write_csv("full_job_rankings.csv")
        logger.info(f"Ranked {len(ranked)} jobs. Check full_job_rankings.csv")

if __name__ == "__main__":
    asyncio.run(main())