"""Plumbing check with fake models: no network, nothing published."""
import asyncio, itertools
import main
from forecasting_tools import BinaryQuestion, BinaryPrediction
import my_bot

calls = []
class Fake:
    def __init__(self, name, pct): self.name, self.pct = name, pct
    async def invoke(self, prompt):
        assert 'Argue against your first answer' in prompt
        calls.append(self.name)
        return f"Probability: {self.pct}%"

async def fake_parse(text, *a, **k):
    return BinaryPrediction(prediction_in_decimal=int(text.split()[1].rstrip('%')) / 100)

async def no_research(self, q): return "none"

main.structure_output = fake_parse
main.FallTemplateBot2026.run_research = no_research
bot = my_bot.build(publish=False, forecasters=[Fake("A", 20), Fake("B", 40)])
q = BinaryQuestion(question_text="Test?", page_url="https://example.com/q")
report = asyncio.run(bot.forecast_question(q))
print("calls:", calls)
print("combined:", report.prediction)
assert calls.count("A") == 1 and calls.count("B") == 1
assert abs(report.prediction - 0.30) < 1e-9
print("PASS")
