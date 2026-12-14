"""Build the assessment report after predict.py and score.py."""
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas

out = Path("output/pdf")
out.mkdir(parents=True, exist_ok=True)
c = Canvas(str(out / "freight-rates.pdf"), pagesize=(612, 792), invariant=True)
c.setTitle("Freight rate prediction | 2025 validation and December forecast")
ink, teal, muted, pale = "#102E3A", "#00675F", "#455D68", "#E6F3EF"
metrics = pd.read_csv("metrics.csv").set_index(["start", "model"])
rates = pd.read_csv("data/december_chart_inputs.csv").predicted_rate


def label(y, value, x=44, size=11, color=ink, bold=False):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawString(x, 792 - y, value)


def paragraph(y, value):
    for line in simpleSplit(value, "Helvetica", 11, 522):
        label(y, line, color=muted)
        y += 15


def block(y, height, color=pale):
    c.setFillColor(HexColor(color))
    c.rect(44, 792 - y - height, 524, height, fill=1, stroke=0)


def header(page, section, title):
    label(43, "SPOTTER    /    MACHINE LEARNING ASSESSMENT", size=9, color=teal, bold=True)
    label(43, section, 450, 9, teal, True)
    label(91, title, size=28, bold=True)
    block(743, 1)
    label(761, "FREIGHT RATES     /     2025     /     USD PER LOAD", size=8, color=muted, bold=True)
    label(761, f"0{page}    /    02", 528, 8, teal, True)


header(1, "01    VALIDATION", "Forecasting freight rates")
latest = metrics.loc[9, "Model"]
gain = 1 - latest.mae / metrics.loc[9, "Baseline"].mae
block(116, 76)
for x, number, caption in [(58, f"${latest.mae:.2f}", "Mean absolute error"),
                           (232, f"{gain:.1%}", "Reduction vs. baseline"),
                           (414, f"{latest.test:,.0f}", "Sep-Oct test loads")]:
    label(151, number, x, 22, teal, True)
    label(174, caption, x, 10)
label(224, "Testing on future months", size=15, bold=True)
paragraph(246, "The 12,000 unlabeled loads span November and December. To simulate that two-month forecast, I trained on earlier dates and evaluated the next two months. Random splits would mix future market conditions into training. Each fit learned its own fill values and city effects.")
block(302, 27, ink)
for x, title in zip([54, 155, 232, 323, 421, 499], ["Training", "Loads", "Test", "Loads", "Base MAE", "Fit MAE"]):
    label(320, title, x, 10, "#FFFFFF", True)
for i, start in enumerate([7, 9]):
    row = metrics.loc[start, "Model"]
    base = metrics.loc[start, "Baseline"]
    if i == 1:
        block(358, 29)
    values = [("Jan-Jun", "Jan-Aug")[i], f"{row.train:,.0f}", ("Jul-Aug", "Sep-Oct")[i],
              f"{row.test:,.0f}", f"${base.mae:.2f}", f"${row.mae:.2f}"]
    for x, value in zip([54, 155, 232, 323, 421, 499], values):
        label(348 + i * 29, value, x, 10.5, ink, x == 499)
paragraph(411, "The baseline multiplies miles by the training median dollars per mile for that equipment. Mean absolute error (MAE) averages the size of each miss in dollars. Both windows informed model development, so these are internal comparisons. Spotter holds the final labels.")
label(484, "Where the model still misses", size=15, bold=True)
paragraph(506, f"In September and October the median absolute error was ${latest.median_error:.2f}, but root mean squared error reached ${latest.rmse:.2f}. A few large misses matter for budgeting. The model underpriced loads by ${-latest.bias:.2f} on average in this window. All test loads count, including extreme rates.")
label(585, "What changed the estimate", size=15, bold=True)
paragraph(607, "Median rates fell from $2.68 per mile on trips up to 300 miles to $1.91 above 2,000 miles. I modeled dollars per mile with a curved distance effect, then multiplied by miles. Equipment, weight, pickup, delivery, market conditions and calendar features adjust that estimate.")
paragraph(674, "The quote signal looked useful in September, when its correlation with dollars per mile was +0.48. In October it reversed to -0.43. I excluded it because its direction was unreliable across months.")
c.showPage()

header(2, "02    FORECAST", "Lexington to Fort Wayne")
paragraph(118, "For this 360-mile dry van load, weight stays at 32,000 lb. Only the date changes across the 31 predictions. The chart below comes directly from the supplied scorer.")
chart = ImageReader("scorer_results/candidate_december.png")
w, h = chart.getSize()
height = 524 * h / w
c.drawImage(chart, 44, 792 - 156 - height, width=524, height=height, mask="auto")
block(397, 42)
label(423, f"December low    ${rates.min():.2f}      /      Average    ${rates.mean():.2f}      /      High    ${rates.max():.2f}",
      61, 12, teal, True)
label(470, "Reading the curve", size=15, bold=True)
paragraph(492, f"The rising line reflects the fitted time trend and progress through a quarter-ending month. Weekday effects add small dips. The chart has no market index, so I held it at the last 30 training days' median. With that fallback on every September-October load, MAE rose to ${metrics.loc[9, 'Without market'].mae:.2f}. December holiday behavior remains untested.")
label(572, "Cleaning and fitting", size=15, bold=True)
paragraph(594, "Of 48,000 training loads, 300 lacked weights and 292 had negative weights. I replaced both with the training median for the equipment type. The market fallback covered 374 missing training values. New cities receive no city adjustment, so other inputs determine their estimate.")
paragraph(661, "Huber regression limits the influence of extreme rates without dropping rows. A ridge penalty stabilizes city estimates. I refit on January through October, matched predictions to the template by load ID and rounded to cents. The scorer checks files and draws the chart.")
c.save()
