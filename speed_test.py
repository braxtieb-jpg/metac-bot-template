"""Stopwatch: one practice question, one try per free model. Publishes nothing."""
import asyncio, re, time

from forecasting_tools import GeneralLlm, MetaculusClient

from my_bot import HABITS  # same checking habits the live bot uses

MODELS = [
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",  # what the bot uses now
    "openrouter/nvidia/nemotron-3.5-lightning:free",
    "openrouter/z-ai/glm-5.3:free",
    "openrouter/google/gemma-4-31b-it:free",
]


async def time_one(model, prompt):
    assert model.endswith(":free"), model
    start = time.time()
    try:
        llm = GeneralLlm(model=model, temperature=0.3, timeout=600, allowed_tries=1)
        text = await llm.invoke(prompt)
        found = re.findall(r"Probability:\s*\**\s*([\d.]+)\s*%", text)
        result = f"ok, answered {found[-1]}%" if found else "answered, no number in the asked format"
    except Exception as error:
        result = f"failed: {type(error).__name__}"
    print(f"SPEED | {model} | {time.time() - start:.0f}s | {result}", flush=True)


async def main():
    questions = MetaculusClient().get_all_open_questions_from_tournament("bot-testing-area")
    q = next(x for x in questions if type(x).__name__ == "BinaryQuestion")
    prompt = (f"You are a professional forecaster.\n\nQuestion: {q.question_text}\n\n"
              f"Background: {q.background_info}\n\nResolution criteria: {q.resolution_criteria}\n\n"
              f"{q.fine_print}\n\n{HABITS}\n\nReason briefly, then end with: \"Probability: ZZ%\"")
    print("SPEED | question", q.page_url, flush=True)
    await asyncio.gather(*(time_one(m, prompt) for m in MODELS))


asyncio.run(main())
