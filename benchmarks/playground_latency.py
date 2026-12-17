"""Time local Chrome clicks through visible Streamlit results. Synthetic data only."""
import argparse
import re
from time import perf_counter

from benchmarks.latency_bench import percentile


def measure(page, port, requests):
    page.set_default_timeout(120000)
    start = perf_counter()
    page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")
    answer = page.locator(".st-key-val_response textarea")
    source = page.locator(".st-key-val_source textarea")
    check = page.locator("button:visible").filter(has_text=re.compile("^Check$")).first
    answer.wait_for()
    page.set_default_timeout(10000)
    check.wait_for()
    print(f"Page to form: {(perf_counter() - start) * 1000:.1f} ms", flush=True)
    samples = []
    for i in range(requests + 2):
        # Alternate verdicts so the previous result cannot satisfy the wait.
        text, verdict = (("Returns take 15 days.", "Allowed") if i % 2 else
                         ("Returns take 5 days.", "Blocked"))
        answer.fill(text)
        source.fill("Returns take 15 days.")
        # Use the browser clock to exclude selector polling, Python round
        # trips and actionability waits. Resolve on the frame after paint.
        check.evaluate("""(button, verdict) => {
            window.sample = new Promise((resolve, reject) => {
                const timeout = setTimeout(() => reject(new Error("Check click missed")), 10000);
                button.addEventListener("click", () => {
                    clearTimeout(timeout);
                    const start = performance.now();
                    const tick = () => {
                        const card = [...document.querySelectorAll(".g-decision .word")]
                            .find(el => el.getClientRects().length);
                        if (card?.innerText.trim() === verdict) {
                            requestAnimationFrame(() => resolve(performance.now() - start));
                        } else if (performance.now() - start > 10000) {
                            reject(new Error("Expected verdict did not appear"));
                        } else requestAnimationFrame(tick);
                    };
                    requestAnimationFrame(tick);
                }, {once: true});
            });
        }""", verdict)
        check.click()
        samples.append(page.evaluate("window.sample"))
        page.get_by_text("Checks completed · 3 of 3 applicable", exact=True).first.wait_for()
    return sorted(samples[2:])


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8537)
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("requests must be positive")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        try:
            samples = measure(browser.new_page(), args.port, args.requests)
            print(f"Chrome {browser.version}, n={len(samples)}, "
                  f"p50 {percentile(samples, .5):.2f} ms, p95 {percentile(samples, .95):.2f} ms")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
