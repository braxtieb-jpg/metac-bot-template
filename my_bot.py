"""Template bot, with forecasts split across two model families, then combined."""
import argparse, asyncio, itertools, logging

from forecasting_tools import GeneralLlm, MetaculusClient

from bot_helpers import check_environment, silence_noisy_dependencies
from main import FallTemplateBot2026

FORECASTERS = [
    "openrouter/anthropic/claude-opus-5.5",
    "openrouter/openai/gpt-6-sol",
]


class MixedBot(FallTemplateBot2026):
    def __init__(self, *args, forecasters=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._turn = itertools.cycle(
            forecasters
            or [GeneralLlm(model=m, temperature=0.3, timeout=160, allowed_tries=2)
                for m in FORECASTERS]
        )

    def get_llm(self, purpose="default", guarantee_type=None):
        if purpose == "default" and guarantee_type == "llm":
            return next(self._turn)
        return super().get_llm(purpose, guarantee_type)


def build(publish, forecasters=None):
    return MixedBot(
        research_reports_per_question=1,
        predictions_per_research_report=6,  # three from each model
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        forecasters=forecasters,
    )


if __name__ == "__main__":
    silence_noisy_dependencies()
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["tournament", "test_questions"], default="tournament")
    mode = p.parse_args().mode
    check_environment(strict=True)
    bot, client = build(publish=True), MetaculusClient()
    if mode == "test_questions":
        bot.skip_previously_forecasted_questions = False
        targets = ["bot-testing-area"]
    else:
        targets = [client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID]
    reports = []
    for t in targets:
        reports += asyncio.run(bot.forecast_on_tournament(t, return_exceptions=True))
    bot.log_report_summary(reports)
