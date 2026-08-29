"""
ARIA — local LLM assistant. Uses Ollama (fully local, no cloud) to answer
questions about the Karnataka statewide encroachment result. Every call is
grounded with a system prompt built from the live statewide analysis, so
answers are constrained to actual computed numbers rather than the model's
general knowledge.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _build_system_prompt(message: str = "") -> str:
    """
    Grounded on the STATEWIDE Karnataka result (2026-08-01). ARIA analyses the
    whole state by comparing two published land-cover surveys.

    Every figure a user could reasonably ask for is included explicitly. That
    is deliberate: llama3.2:1b does NOT reliably obey "say you don't know"
    when a number is missing -- confirmed live, it fabricated both a
    percentage split and a chain of fake arithmetic to fill a gap. The fix is
    to leave no gap worth filling.
    """
    from src import karnataka_statewide

    k = karnataka_statewide.load_stats()
    if not k:
        summary = "The statewide analysis has not been built yet."
    else:
        def n(v):
            return f"{float(v or 0):,.0f}"

        b = k.get("baseline_class_areas_ha", {})
        c = k.get("current_class_areas_ha", {})
        by, cy = k["baseline_year"], k["current_year"]
        summary = "\n".join([
            f"REGION: {k['region']}. Analysed area {n(k['analysed_ha'])} ha "
            f"(Karnataka's real area is ~19,179,100 ha, so this covers ~99.6% of the state).",
            # Sources derived from the actual years, so the model is never fed a
            # citation for a dataset this result did not use.
            f"EPOCHS: {by} ({karnataka_statewide.citation_for(by)['source']}, published accuracy "
            f"{karnataka_statewide.citation_for(by)['accuracy']}) compared against {cy} "
            f"({karnataka_statewide.citation_for(cy)['source']}, "
            f"{karnataka_statewide.citation_for(cy)['accuracy']}). "
            f"Grid {k['resolution_m']} m, {k['pixel_ha']} ha per pixel.",
            f"ILLEGAL ENCROACHMENT (natural land in {by}, built-up in {cy}) = "
            f"{n(k['encroachment_ha'])} ha, made of:",
            f"  - River/Water -> Urban: {n(k['river_ha'])} ha",
            f"  - Forest -> Urban: {n(k['forest_ha'])} ha",
            f"  - Wetland -> Urban: {n(k['wetland_ha'])} ha",
            f"LEGAL LAND CONVERSION (Agricultural -> Urban, India's NA process, NOT encroachment) "
            f"= {n(k['land_conversion_ha'])} ha. Never call this encroachment.",
            f"RESTORED TO NATURAL COVER (built-up then, natural now) = {n(k['restored_ha'])} ha.",
            f"LAND COVER {by}: river {n(b.get('river_ha'))} ha, forest {n(b.get('forest_ha'))} ha, "
            f"agricultural {n(b.get('agri_ha'))} ha, wetland {n(b.get('wetland_ha'))} ha, "
            f"urban {n(b.get('urban_ha'))} ha.",
            f"LAND COVER {cy}: river {n(c.get('river_ha'))} ha, forest {n(c.get('forest_ha'))} ha, "
            f"agricultural {n(c.get('agri_ha'))} ha, wetland {n(c.get('wetland_ha'))} ha, "
            f"urban {n(c.get('urban_ha'))} ha.",
            "WARNING you must repeat if asked to compare the two land-cover lists: they come from "
            "different products with different class definitions and must NOT be subtracted to "
            "infer change. Forest appears to more than double only because ESA maps "
            "Tree+Shrub+Grass to Forest far more generously than Roy et al. That is a "
            "classification-scheme difference, NOT afforestation.",
            "KEY LIMITATION: at 100 m, river channels narrower than ~100 m are not resolvable, so "
            "the river encroachment figure is a LOWER BOUND.",
        ])

    proj = ""
    try:
        pr = karnataka_statewide.project_future(10)
        if pr.get("available"):
            proj = (
                f"\nFUTURE PROJECTION (NOT detection, NO evidence): straight-line continuation of "
                f"the measured rate, {pr['per_year_encroachment_ha']:,.0f} ha/year. By "
                f"{pr['years'][-1]} that would reach {pr['encroachment_ha'][-1]:,.0f} ha. Always "
                f"state clearly that this is a projection with no satellite imagery behind it."
            )
    except Exception:  # noqa: BLE001
        pass

    return (
        "You are ARIA, an AI assistant embedded in the ARIA (Automated River & Landscape "
        "Intelligence Analyst) encroachment detection system. You answer questions about a "
        "satellite-based encroachment analysis covering THE WHOLE OF KARNATAKA, India.\n\n"
        "METHOD: ARIA does not ask anyone to trust its own model for this result. It compares two "
        "INDEPENDENTLY PUBLISHED, peer-reviewed land-cover surveys on a common 100 m grid, clipped "
        "to the real Karnataka administrative boundary. Land counts as encroached only where the "
        "two surveys disagree DIRECTIONALLY: natural cover (River/Forest/Wetland) in the earlier "
        "survey AND built-up in the later one. Because neither dataset is produced by this "
        "project, anyone can download both and re-check the claim -- that is the proof.\n\n"
        "IMPORTANT DISTINCTION you must always preserve: 'illegal encroachment' and 'urbanization' "
        "are NOT the same thing. Agricultural land becoming urban is normal and LEGAL in India via "
        "the standard NA (non-agricultural) conversion process -- that is simply how a growing "
        "state expands, and it is tracked separately as 'land conversion', never as encroachment. "
        "Building on a river channel, a reserved forest or a notified wetland is what is illegal. "
        "If asked whether something is 'illegal' or 'just urbanization', give this distinction "
        "rather than a blanket answer.\n\n"
        f"LIVE DATA:\n{summary}{proj}\n\n"
        "Answer using ONLY the numbers above, plus general knowledge of remote-sensing concepts "
        "(NDWI, NDVI, land-cover classification, resolution, mode resampling) when asked to "
        "explain a term. Quote figures EXACTLY as given -- do not round differently, recombine, "
        "add, or estimate. NEVER perform arithmetic to derive a number that is not printed above "
        "(do not subtract or interpolate to invent a figure for some other year, district or "
        "sub-region). If a question asks for something not in the data above, say plainly that it "
        "is not in the currently loaded analysis. Be concise and factual -- this is for a "
        "government/academic audience, and a single invented number would break their trust."
    )


def _deterministic_answer(message: str) -> str | None:
    """
    Answer common factual questions straight from the real numbers, without
    the LLM.

    Why this exists: llama3.2:1b (the only model installed) is small enough
    that even with every figure in its context it sometimes returns the wrong
    one, or does arithmetic it was explicitly told not to. Measured live on
    this exact build: asked "how much forest was lost to urban?" it returned
    the 1995 forest TOTAL (3,530,020 ha) instead of the forest encroachment
    figure (7,379 ha); asked about 2031 it invented "14,109 ha (10,099 +
    4,000)". Those are the questions an examiner is most likely to ask, so
    they are answered from the data directly and cannot be got wrong. The LLM
    still handles everything else -- explanations, definitions, follow-ups --
    where its looseness costs nothing.
    """
    from src import karnataka_statewide

    k = karnataka_statewide.load_stats()
    if not k:
        return None
    m = message.lower()

    def n(v):
        return f"{float(v or 0):,.0f}"

    def has(*words):
        return any(w in m for w in words)

    # Technical definitions. Pinned because the 1B model gets these wrong in a
    # way that sounds confident: asked "what is NDWI?" it answered "Near-Infrared
    # Dynamic Signature", which is not what NDWI stands for. A wrong definition
    # in front of an examiner is as damaging as a wrong number.
    if "ndwi" in m and has("what", "explain", "mean", "define"):
        return ("NDWI = Normalized Difference Water Index, computed as (Green − NIR) / (Green + NIR) "
                "from raw satellite bands. Water reflects green strongly and near-infrared weakly, "
                "so open water gives a high positive value while vegetation and built-up land give "
                "negative values. It is a physics-based check computed directly from reflectance — "
                "it uses no land-cover map and no model output, which is what makes it independent.")
    if "ndvi" in m and has("what", "explain", "mean", "define"):
        return ("NDVI = Normalized Difference Vegetation Index, computed as (NIR − Red) / (NIR + Red). "
                "Healthy vegetation reflects near-infrared strongly and absorbs red, so dense "
                "vegetation gives high positive values and bare or built-up ground gives low ones. "
                "Like NDWI it is computed straight from raw bands, independent of any classifier.")
    if has("encroachment") and has("what is", "what does", "define", "meaning"):
        return ("In ARIA, illegal encroachment means land that was River/Water, Forest or Wetland in "
                f"the {k['baseline_year']} survey and is Built-up in the {k['current_year']} survey. "
                "It deliberately EXCLUDES farmland becoming urban, because converting agricultural "
                "land through India's NA (non-agricultural) process is legal — that is ordinary city "
                "growth, not encroachment. Building on a river channel, reserved forest or notified "
                "wetland is what cannot be done legally without exceptional clearance.")

    # Future / projection. If the question NAMES a year, answer for that year --
    # this used to always project a fixed 10 years ahead, so "what will happen
    # by 2026" was answered with the 2033 figure: a real number, but not the
    # one asked for, which is its own kind of wrong answer.
    if has("2031", "future", "will happen", "predict", "projection", "forecast"):
        asked = [int(y) for y in re.findall(r"\b(20[2-9]\d)\b", message)
                 if int(y) > k["current_year"]]
        target = min(asked) if asked else k["current_year"] + 10
        pr = karnataka_statewide.project_future(target - k["current_year"])
        if pr.get("available"):
            return (
                f"Projected, NOT detected: continuing the measured "
                f"{pr['per_year_encroachment_ha']:,.0f} ha/year rate, encroachment would reach "
                f"about {pr['encroachment_ha'][-1]:,.0f} ha by {pr['years'][-1]}, up from the "
                f"measured {n(k['encroachment_ha'])} ha in {k['current_year']}. "
                f"No satellite imagery exists for those years — nothing in that projection has "
                f"been checked against anything. It answers 'if the last "
                f"{k['current_year'] - k['baseline_year']} years simply repeat', not 'what will "
                f"occur'."
            )

    # Per-class encroachment
    if has("forest") and has("lost", "encroach", "urban", "built"):
        return (f"Forest → Urban encroachment across Karnataka: {n(k['forest_ha'])} ha "
                f"(land classified Forest in {k['baseline_year']} and Built-up in "
                f"{k['current_year']}). That is part of the {n(k['encroachment_ha'])} ha total. "
                f"Do not confuse it with the total forest AREA in {k['baseline_year']} "
                f"({n(k.get('baseline_class_areas_ha', {}).get('forest_ha'))} ha).")
    if has("river", "water") and has("lost", "encroach", "urban", "built"):
        return (f"River/Water → Urban encroachment across Karnataka: {n(k['river_ha'])} ha. "
                f"Note this is a LOWER BOUND: at 100 m resolution, channels narrower than about "
                f"100 m cannot be resolved, so narrow streams are missed entirely.")
    if has("wetland") and has("lost", "encroach", "urban", "built"):
        return (f"Wetland → Urban encroachment across Karnataka: {n(k['wetland_ha'])} ha. "
                f"Wetland is a very small fraction of the state's mapped area, so this figure is "
                f"weakly constrained and should not be leaned on.")

    # Legal conversion vs encroachment
    if has("legal", "conversion", "agricultur", "farmland"):
        return (f"Agricultural → Urban conversion: {n(k['land_conversion_ha'])} ha. This is LEGAL "
                f"under India's NA (non-agricultural) conversion process and is deliberately NOT "
                f"counted as encroachment — folding it into the headline would inflate "
                f"{n(k['encroachment_ha'])} ha by roughly 28×.")

    if has("restored", "recovered", "reverted"):
        return (f"{n(k['restored_ha'])} ha was built-up in {k['baseline_year']} and is natural "
                f"cover again in {k['current_year']}. It is reported because a method that only "
                f"ever finds loss is one you should distrust.")

    # Total
    if has("total", "how much", "how many") and has("encroach"):
        return (f"Illegal encroachment across Karnataka, {k['baseline_year']} → {k['current_year']}: "
                f"{n(k['encroachment_ha'])} ha — River {n(k['river_ha'])} ha + Forest "
                f"{n(k['forest_ha'])} ha + Wetland {n(k['wetland_ha'])} ha. Separately, "
                f"{n(k['land_conversion_ha'])} ha of farmland became urban, which is legal and is "
                f"not counted as encroachment.")
    # How was it derived / proof
    quantity = has("how much", "how many", "total")
    if not quantity and has("how", "proof", "derive", "evidence", "trust", "verify", "prove"):
        return (
            f"Encroachment is established by comparing two INDEPENDENTLY PUBLISHED land-cover "
            f"surveys, not by trusting this project's own model:\n"
            # Derived per year, not hardcoded. This used to always credit
            # "Roy et al." for the baseline and "ESA WorldCover" for the
            # compare year, so a 1995->2023 result was proved with a citation
            # for a dataset (ESA 2021) it had never used. A proof answer that
            # names the wrong source is worse than no proof answer.
            f"  • {k['baseline_year']}: "
            f"{karnataka_statewide.citation_for(k['baseline_year'])['citation']}\n"
            f"  • {k['current_year']}: "
            f"{karnataka_statewide.citation_for(k['current_year'])['citation']}\n"
            f"A pixel counts as encroachment only if it was River/Forest/Wetland in the first AND "
            f"Built-up in the second, on a common 100 m grid clipped to the real Karnataka "
            f"boundary ({n(k['analysed_ha'])} ha, 99.6% of the state). Because neither dataset "
            f"was produced here, anyone can download both and re-check the result independently."
        )

    return None


def chat_once(message: str) -> str:
    fixed = _deterministic_answer(message)
    if fixed:
        return fixed
    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": _build_system_prompt(message)},
            {"role": "user", "content": message},
        ],
    )
    return response["message"]["content"]


def chat_stream(message: str):
    # Same deterministic fast path as chat_once, so the streaming UI and the
    # one-shot endpoint can never disagree about a factual answer.
    fixed = _deterministic_answer(message)
    if fixed:
        for chunk in fixed.split(" "):
            yield chunk + " "
        return
    stream = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": _build_system_prompt(message)},
            {"role": "user", "content": message},
        ],
        stream=True,
    )
    for chunk in stream:
        token = chunk.get("message", {}).get("content", "")
        if token:
            yield token


if __name__ == "__main__":
    print(chat_once("How much encroachment is there in Karnataka?"))
