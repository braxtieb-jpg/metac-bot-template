"""Template bot on free models only: two model families, one forecast each, then combined.

Sized for OpenRouter's free limit (50 requests a day): 2 model calls per question when the
answers end in the asked format, 4 when a model has to read them.
"""
import argparse, asyncio, itertools, logging

from forecasting_tools import GeneralLlm, MetaculusClient

import main

from bot_helpers import check_environment, silence_noisy_dependencies
from main import FallTemplateBot2026
from read_answer import read_answer

MAIN = "openrouter/nvidia/nemotron-3.5-lightning:free"  # speed test: 94s, the old Ultra model took 738s
SECOND = "openrouter/z-ai/glm-5.3:free"  # often busy; free listing ends 2027-01-07


def free_llm(model, temperature, tries=3):
    assert model.endswith(":free"), f"not a free model: {model}"
    return GeneralLlm(model=model, temperature=temperature, timeout=240, allowed_tries=tries)


class WithBackup:
    """Ask the first model once; if it is busy or fails, ask the backup."""

    def __init__(self, first, backup):
        self.first, self.backup = first, backup

    async def invoke(self, prompt):
        try:
            return await self.first.invoke(prompt)
        except Exception as error:
            logging.warning("First model failed (%s); using backup.", type(error).__name__)
            return await self.backup.invoke(prompt)


# House checking habits, handed to the forecaster with its research. No personal data.
HABITS = """Checks before you answer:
- Check every number and date against the research.
- Say which parts are your own opinion.
- Never invent a fact to fill a gap; if something is unknown, widen your uncertainty.
- Argue against your first answer, then revise it."""


_model_reader = main.structure_output


async def structure_output(text_to_structure, output_type, *args, **kwargs):
    """Read the answer locally when it is in the exact format; otherwise ask the parser model."""
    answer = read_answer(text_to_structure, output_type, kwargs.get("additional_instructions") or "")
    if answer is not None:
        logging.info("Read the answer locally (no request used).")
        return answer
    logging.info("Answer not in the exact format; asking the parser model.")
    return await _model_reader(text_to_structure, output_type, *args, **kwargs)


main.structure_output = structure_output


class MixedBot(FallTemplateBot2026):
    _structure_output_validation_samples = 1

    async def run_research(self, question):
        return await super().run_research(question) + "\n\n" + HABITS

    def __init__(self, *args, forecasters=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._turn = itertools.cycle(
            forecasters
            or [free_llm(MAIN, 0.3),
                WithBackup(free_llm(SECOND, 0.3, tries=1), free_llm(MAIN, 0.3))]
        )

    def get_llm(self, purpose="default", guarantee_type=None):
        if purpose == "default" and guarantee_type == "llm":
            return next(self._turn)
        return super().get_llm(purpose, guarantee_type)


def build(publish, forecasters=None):
    return MixedBot(
        research_reports_per_question=1,
        predictions_per_research_report=2,  # one from each model
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,  # would cost a request per question
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        forecasters=forecasters,
        llms={
            "default": free_llm(MAIN, 0.3),
            "parser": free_llm(MAIN, 0),
            "summarizer": free_llm(MAIN, 0),
            "researcher": "keenable",  # web search, no key, no cost
        },
    )


if __name__ == "__main__":
    silence_noisy_dependencies()
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["tournament", "test_questions"], default="tournament")
    mode = p.parse_args().mode
    check_environment(strict=True)
    client = MetaculusClient()
    if mode == "test_questions":  # practice area, one question, nothing published
        bot = build(publish=False)
        bot.skip_previously_forecasted_questions = False
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")[:1]
        reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    else:  # MiniBench only: the daily free limit is too small for both
        bot = build(publish=True)
        reports = asyncio.run(bot.forecast_on_tournament(
            client.CURRENT_MINIBENCH_ID, return_exceptions=True))
    bot.log_report_summary(reports)
