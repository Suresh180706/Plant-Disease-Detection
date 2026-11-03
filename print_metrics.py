
from pathlib import Path
import matplotlib.pyplot as plt

# Custom CNN metrics from your actual evaluation output
metrics = [
    "===== PLANT DISEASE MODEL METRICS =====",
    "Model              : Custom CNN",
    "Accuracy           : 92.72%",
    "Macro Precision    : 92.37%",
    "Macro Recall       : 91.24%",
    "Macro F1-Score     : 91.53%",
    "Weighted Precision : 92.88%",
    "Weighted Recall    : 92.72%",
    "Weighted F1-Score  : 92.61%",
    "=======================================",
]

fig, ax = plt.subplots(figsize=(12, 4.5))

fig.patch.set_facecolor("#171717")
ax.set_facecolor("#171717")
ax.axis("off")

ax.text(
    0.02,
    0.90,
    "\n".join(metrics),
    color="white",
    fontsize=14,
    fontfamily="monospace",
    verticalalignment="top",
    transform=ax.transAxes,
    linespacing=1.5,
)

output_path = Path("results_grouped/custom_cnn_metrics.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_path,
    dpi=200,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight",
    pad_inches=0.3,
)

plt.close()

print(f"Metrics image saved to: {output_path}")
