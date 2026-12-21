"""Rebuild the programmatic report and figures without changing the final PDF."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/colab_run"
OUTPUT = ROOT / "dist" / "report_rebuild"
TITLE = "Evaluating the Accuracy and Robustness of AI-Generated Image Detection"
AUTHOR = "Abkariyyah Ahmed"
PAPER = "https://doi.org/10.1109/ACCESS.2024.3356122"
DATA = "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images"
CIFAR = "https://www.cs.toronto.edu/~kriz/cifar.html"


def load() -> dict:
    audit = json.loads((ARTIFACTS / "manifest/audit.json").read_text())
    baseline = json.loads((ARTIFACTS / "continuation/baseline_max_iter_2000/run.json").read_text())
    initial = json.loads((ARTIFACTS / "cnn_initial/run.json").read_text())
    cnn = json.loads((ARTIFACTS / "cnn_adjusted/run.json").read_text())
    test = json.loads((ARTIFACTS / "final_test/metrics.json").read_text())
    assert audit["seed"] == baseline["seed"] == cnn["seed"] == 42
    assert baseline["converged"] and baseline["n_iter"] < baseline["max_iter"]
    assert cnn["best_epoch"] == 14 and cnn["dropout"] == 0.6
    assert test["split"] == "test" and test["samples"] == 20000
    return dict(audit=audit, baseline=baseline, initial=initial, cnn=cnn, test=test)


def make_loss_figure() -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    histories = {}
    for name in ("cnn_initial", "cnn_adjusted"):
        with (ARTIFACTS / name / "history.csv").open(newline="") as stream:
            histories[name] = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.2), sharey=True)
    for ax, (name, dropout) in zip(axes, (("cnn_initial", "0.5"), ("cnn_adjusted", "0.6"))):
        rows = histories[name]
        epochs = [int(row["epoch"]) for row in rows]
        ax.plot(epochs, [float(row["train_loss"]) for row in rows], label="Training", linewidth=2)
        ax.plot(epochs, [float(row["validation_loss"]) for row in rows], label="Validation", linewidth=2)
        ax.set(title=f"Dropout {dropout}", xlabel="Epoch", xticks=range(1, 16, 2))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Cross-entropy loss")
    fig.tight_layout()
    target = OUTPUT / "loss_curves_comparison.png"
    fig.savefig(target, dpi=220)
    plt.close(fig)
    return target


def make_confusion_figure(records: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.25))
    for ax, (label, key) in zip(axes, (("Logistic regression", "baseline"), ("CNN", "cnn"))):
        cm = records["test"]["results"]["clean"][key]["metrics"]["confusion_matrix"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=10000)
        ax.set(title=label, xlabel="Predicted", ylabel="Actual",
               xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "Fake"],
               yticklabels=["Real", "Fake"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                        color="white" if cm[i][j] > 5000 else "black", fontsize=12)
    for ax in axes:
        ax.tick_params(labelsize=10, length=0)
        ax.xaxis.label.set_size(10)
        ax.yaxis.label.set_size(10)
        ax.title.set_size(11)
    fig.tight_layout(pad=1.0)
    target = OUTPUT / "clean_confusions_comparison.png"
    fig.savefig(target, dpi=220)
    plt.close(fig)
    return target


def make_error_figure() -> Path:
    """Enlarge the first four examples already displayed in each saved error strip."""
    fig, axes = plt.subplots(2, 4, figsize=(7.05, 2.7))
    for row, name in enumerate(("baseline", "cnn")):
        with Image.open(ARTIFACTS / "final_test" / f"{name}_errors.png") as saved:
            assert saved.size == (2160, 360)
            for column in range(4):
                x = column * 270
                axes[row, column].imshow(saved.crop((x + 22, 82, x + 268, 328)))
                axes[row, column].axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02,
                        wspace=0.07, hspace=0.08)
    target = OUTPUT / "clean_error_examples.png"
    fig.savefig(target, dpi=220)
    plt.close(fig)
    return target


def prose(records: dict) -> dict[str, str]:
    audit, baseline, initial, cnn, test = (records[k] for k in ("audit", "baseline", "initial", "cnn", "test"))
    clean = test["results"]["clean"]
    gain = 100 * (clean["cnn"]["metrics"]["accuracy"] - clean["baseline"]["metrics"]["accuracy"])
    assert round(gain, 2) == 26.63
    return {
        "question": "I compared a simple classifier with a convolutional neural network (CNN) to ask whether the CNN's extra training cost improves detection enough to justify it. I then tested whether that advantage survived blur and JPEG compression. Images can be altered before they are shared, so clean-image accuracy alone may hide an important weakness.",
        "data": "CIFAKE pairs 60,000 real CIFAR-10 images [1] with 60,000 synthetic images Bird and Lotfi made using Stable Diffusion 1.4 [2, 3]. All are 32 x 32 RGB. The provided test set has 20,000 images. To prevent exact-image leakage, I hashed decoded pixels and excluded 920 repeated training images and 378 training images matching test images. A seed-42 stratified split of the remaining data produced 78,961 training and 19,741 validation images; the test set stayed intact. No exact pixel hashes overlap across splits. Converting to RGB and scaling values to [0, 1] gave both models consistent inputs.",
        "eda": "After exclusions, training contains 40,000 real and 38,961 fake images. The example grid shows recognizable animals and vehicles in both classes despite the small image size. Fake images appear somewhat shifted toward higher average edge strength, but the distributions overlap substantially. A single measure of sharpness therefore appears unlikely to separate the classes reliably; this motivated testing whether a CNN could combine local visual patterns. The plots do not show which features the CNN actually learned.",
        "models": "L2 logistic regression is a simple baseline using the same 3,072 normalized pixel values, flattened into one vector (lbfgs, C = 1). Its linear decision boundary does not explicitly model neighboring pixels. The CNN can learn local spatial relationships, textures, and edges: it has 32- and 64-channel convolution blocks with ReLU and max pooling, then a 128-unit head, dropout, and two logits (544,066 parameters). Trained from scratch in PyTorch, it used Adam at 0.001, batch size 128, a 15-epoch budget, and validation-loss checkpoint selection. Both models used the same training and validation datasets.",
        "training": "For the initial CNN, training loss fell from 0.0895 at epoch 12 to 0.0737 at epoch 15, while validation loss rose from its minimum of 0.1433 to 0.1684. That divergence suggested emerging overfitting, so I raised dropout from 0.5 to 0.6 for stronger regularization. The adjusted run reached a lower minimum validation loss (0.1356) and 95.09% validation accuracy versus 94.90% initially: a modest 0.19 percentage point gain. Its epoch-14 checkpoint had the lowest validation loss. Separately, the baseline reached its 1,000-iteration limit; increasing only the limit to 2,000 produced convergence at 1,408 iterations and raised validation accuracy from 68.06% to 68.54%.",
        "cost": f"The converged baseline trained for {baseline['training_seconds']/60:.1f} min in Colab's CPU workflow. The initial and adjusted CNN training runs took {initial['training_seconds']/60:.1f} and {cnn['training_seconds']/60:.1f} min on a Tesla T4. These times use different hardware and exclude data preparation.",
        "results": f"On clean test images, the CNN's accuracy was {gain:.2f} percentage points higher. Validation and test accuracies were close for both selected models (CNN 95.09% and 95.25%; baseline 68.54% and 68.62%), which supports generalization within CIFAKE. Both models used a fixed 0.5 fake-probability threshold.",
        "robustness": "Compared with 95.25% clean accuracy, the CNN lost 14.39 and 30.675 percentage points under blur radii 0.5 and 1.0. JPEG qualities 70 and 30 caused smaller losses of 0.505 and 3.59 points. Under strong blur, logistic regression reached 65.92%, slightly above the CNN's 64.575%; the CNN mislabeled 6,884 of 10,000 fake images as real. Clean accuracy did not guarantee robustness. Blur might remove fine detail used by the CNN, but this mechanism was not measured directly.",
        "errors": "The displayed examples are the first four saved clean-image errors for each model, all synthetic images predicted as real. They include animals and vehicles, and one light-colored dog appears in both rows. Several look soft or low contrast at 32 x 32 pixels, which may make these particular images hard to distinguish by eye. These ordered examples cannot establish a pattern for all mistakes.",
        "discussion": "The CNN earned its additional cost on clean CIFAKE images and remained much more accurate under JPEG compression. Strong blur reversed the comparison: the baseline was slightly more accurate. Overall accuracy and behavior after image processing are different questions. Images may be blurred, compressed, or edited before sharing, but this study tested only two controlled transformations on one dataset and one synthetic generator. The outputs should never be treated as proof of authenticity or grounds for an accusation. Future work should test other generators, resolutions, and natural edits, and consider blur-aware training with new validation data before any further held-out test.",
        "acknowledgment": "Acknowledgment: AI assistance supported code organization and report drafting. The author is responsible for reviewing the final analysis and wording.",
    }


def pdf_report(records: dict, words: dict[str, str], loss_figure: Path,
               confusion_figure: Path, error_figure: Path) -> Path:
    target = OUTPUT / "CIFAKE_Final_Report.pdf"
    page_width, page_height = 612, 792
    c = canvas.Canvas(str(target), pagesize=(page_width, page_height))
    body = ParagraphStyle("body", fontName="Times-Roman", fontSize=11, leading=13.2)
    caption = ParagraphStyle("caption", fontName="Times-Italic", fontSize=11, leading=13.2)
    left, right = 52, 560
    width = right - left

    def text(value: str, y: float, style=body, gap: float = 7) -> float:
        paragraph = Paragraph(value, style)
        _, height = paragraph.wrap(width, 700)
        paragraph.drawOn(c, left, y - height)
        return y - height - gap

    def heading(value: str, y: float) -> float:
        c.setFont("Times-Bold", 12)
        c.drawString(left, y - 12, value)
        return y - 21

    def picture(path: Path, x: float, top: float, w: float, h: float) -> float:
        c.drawImage(ImageReader(str(path)), x, top - h, width=w, height=h,
                    preserveAspectRatio=True, anchor="c", mask="auto")
        return top - h

    def footer(page: int) -> None:
        c.setFont("Times-Roman", 11)
        c.drawCentredString(306, 28, str(page))

    def table(headers: list[str], rows: list[list[str]], y: float, widths: list[float]) -> float:
        x0 = left
        height = 24
        c.setStrokeColor(colors.HexColor("#c5cbd1"))
        c.setFillColor(colors.HexColor("#e8eef4"))
        c.rect(x0, y - height, sum(widths), height, fill=1, stroke=1)
        c.setFillColor(colors.black)
        c.setFont("Times-Bold", 11)
        x = x0
        for label, w in zip(headers, widths):
            c.drawString(x + 5, y - 16, label)
            x += w
        y -= height
        c.setFont("Times-Roman", 11)
        for row in rows:
            x = x0
            for label, w in zip(row, widths):
                c.drawString(x + 5, y - 16, label)
                x += w
            c.line(x0, y - height, x0 + sum(widths), y - height)
            y -= height
        return y - 8

    # Page 1: question, data, and three EDA exhibits.
    y = 745
    c.setFont("Times-Bold", 17)
    c.drawString(left, y, "Evaluating the Accuracy and Robustness of")
    c.drawString(left, y - 20, "AI-Generated Image Detection")
    y -= 42
    c.setFont("Times-Roman", 11)
    c.drawString(left, y, f"{AUTHOR}  |  Images track")
    y -= 22
    y = heading("Question and motivation", y)
    y = text(words["question"], y, gap=4)
    y = heading("Data, split, and exploratory analysis", y)
    y = text(words["data"], y, gap=3)
    y = text(words["eda"], y, gap=3)
    y = picture(ARTIFACTS / "continuation/eda/sample_grid_corrected.png", left, y, width, 210) - 3
    y = text("Figure 1. Example images from the training dataset (real top, synthetic bottom).", y, caption, 3)
    y1 = picture(ARTIFACTS / "eda/class_distribution.png", left, y, 240, 142)
    y2 = picture(ARTIFACTS / "eda/edge_strength.png", left + 268, y, 240, 142)
    y = min(y1, y2) - 3
    y = text("Figures 2-3. Training class counts and grayscale edge strength (1,000 images per class).", y, caption, 0)
    assert y > 43, f"Page 1 overflow: {y}"
    footer(1)
    c.showPage()

    # Page 2: training evidence and clean held-out comparison.
    y = 745
    y = heading("Models and training", y)
    y = text(words["models"], y, gap=4)
    y = picture(loss_figure, left, y, width, 140) - 3
    y = text("Figure 4. Training and validation loss from the initial and adjusted CNN runs.", y, caption, 4)
    y = text(words["training"], y, gap=4)
    y = text(words["cost"], y, gap=4)
    y = heading("Official held-out test: clean images", y)
    test = records["test"]["results"]["clean"]
    rows = []
    for label, key, seconds in (("Logistic", "baseline", records["baseline"]["training_seconds"]),
                                ("CNN", "cnn", records["cnn"]["training_seconds"])):
        m = test[key]["metrics"]
        rows.append([label, f"{m['accuracy']:.2%}", f"{m['precision_fake']:.2%}",
                     f"{m['recall_fake']:.2%}", f"{m['f1_fake']:.2%}", f"{seconds/60:.1f} min"])
    y = table(["Model", "Accuracy", "Precision", "Recall", "Fake F1", "Fit time"],
              rows, y, [88, 84, 84, 78, 80, 94])
    y = text("Table 1. Clean test results. Fake is the positive class; fit times use different hardware.", y, caption, 4)
    y = text(words["results"], y, gap=4)
    y = picture(confusion_figure, left, y, width, 145) - 2
    y = text("Figure 5. Clean test confusion matrices (actual rows, predicted columns).", y, caption, 0)
    assert y > 43, f"Page 2 overflow: {y}"
    footer(2)
    c.showPage()

    # Page 3: robustness, mistakes, and interpretation.
    y = 745
    y = heading("Robustness and mistakes", y)
    result = records["test"]["results"]
    names = {"clean": "Clean", "blur_0.5": "Blur 0.5", "blur_1": "Blur 1.0",
             "jpeg_70": "JPEG 70", "jpeg_30": "JPEG 30"}
    robustness_rows = [[names[key], f"{result[key]['baseline']['metrics']['accuracy']:.3%}",
                        f"{result[key]['cnn']['metrics']['accuracy']:.3%}"] for key in names]
    y = table(["Image condition", "Logistic accuracy", "CNN accuracy"], robustness_rows,
              y, [200, 154, 154])
    y = text("Table 2. Accuracy on the same 20,000 test images under each fixed condition.", y, caption, 5)
    y = text(words["robustness"], y, gap=4)
    y = picture(error_figure, left, y, width, 165) - 2
    y = text("Figure 6. First four saved errors per model (baseline top, CNN bottom); all shown are fake predicted real.", y, caption, 4)
    y = text(words["errors"], y, gap=4)
    y = heading("Discussion and responsible use", y)
    y = text(words["discussion"], y, body, 2)
    y = text(words["acknowledgment"], y, body, 3)
    y = text(f"References: [1] A. Krizhevsky, CIFAR-10 (2009), {CIFAR}.<br/>"
             f"[2] J. J. Bird and A. Lotfi, <i>CIFAKE</i>, IEEE Access (2024), {PAPER}.<br/>"
             f"[3] CIFAKE dataset, Kaggle, {DATA}.", y, body, 0)
    assert y > 43, f"Page 3 overflow: {y}"
    footer(3)
    c.save()
    return target


def docx_report(records: dict, words: dict[str, str], loss_figure: Path,
                confusion_figure: Path, error_figure: Path) -> Path:
    target = OUTPUT / "CIFAKE_Final_Report.docx"
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(0.65)
    section.left_margin = section.right_margin = Inches(0.7)
    for name in ("Normal", "Title", "Heading 1"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(11 if name == "Normal" else 16 if name == "Title" else 12)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_after = Pt(4)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.0
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    title = doc.add_paragraph(style="Title")
    title.add_run(TITLE)
    doc.add_paragraph(f"{AUTHOR}  |  Images track")

    def add_heading(value: str) -> None:
        doc.add_heading(value, level=1)

    def add_picture(path: Path, inches: float) -> None:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.add_run().add_picture(str(path), width=Inches(inches))

    def add_caption(value: str) -> None:
        p = doc.add_paragraph(value)
        p.style = doc.styles["Normal"]
        for run in p.runs:
            run.italic = True

    add_heading("Question and motivation")
    doc.add_paragraph(words["question"])
    add_heading("Data, split, and exploratory analysis")
    doc.add_paragraph(words["data"])
    doc.add_paragraph(words["eda"])
    add_picture(ARTIFACTS / "continuation/eda/sample_grid_corrected.png", 6.0)
    add_caption("Figure 1. Example images from the training dataset (real top, synthetic bottom).")
    table = doc.add_table(rows=1, cols=2)
    for cell in table.rows[0].cells:
        cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    table.cell(0, 0).paragraphs[0].add_run().add_picture(
        str(ARTIFACTS / "eda/class_distribution.png"), width=Inches(2.65))
    table.cell(0, 1).paragraphs[0].add_run().add_picture(
        str(ARTIFACTS / "eda/edge_strength.png"), width=Inches(2.65))
    add_caption("Figures 2-3. Training class counts and grayscale edge strength (1,000 images per class).")
    doc.add_page_break()

    add_heading("Models and training")
    doc.add_paragraph(words["models"])
    add_picture(loss_figure, 6.9)
    add_caption("Figure 4. Training and validation loss from the initial and adjusted CNN runs.")
    doc.add_paragraph(words["training"])
    doc.add_paragraph(words["cost"])
    add_heading("Official held-out test: clean images")
    t = doc.add_table(rows=1, cols=6)
    for cell, value in zip(t.rows[0].cells, ("Model", "Accuracy", "Precision", "Recall", "Fake F1", "Fit time")):
        cell.text = value
    for label, key, seconds in (("Logistic", "baseline", records["baseline"]["training_seconds"]),
                                ("CNN", "cnn", records["cnn"]["training_seconds"])):
        m = records["test"]["results"]["clean"][key]["metrics"]
        cells = t.add_row().cells
        for cell, value in zip(cells, (label, f"{m['accuracy']:.2%}", f"{m['precision_fake']:.2%}",
                                       f"{m['recall_fake']:.2%}", f"{m['f1_fake']:.2%}", f"{seconds/60:.1f} min")):
            cell.text = value
    add_caption("Table 1. Clean test results. Fake is the positive class; fit times use different hardware.")
    doc.add_paragraph(words["results"])
    add_picture(confusion_figure, 6.9)
    add_caption("Figure 5. Clean test confusion matrices (actual rows, predicted columns).")
    doc.add_page_break()

    add_heading("Robustness and mistakes")
    t = doc.add_table(rows=1, cols=3)
    for cell, value in zip(t.rows[0].cells, ("Image condition", "Logistic accuracy", "CNN accuracy")):
        cell.text = value
    for key, label in (("clean", "Clean"), ("blur_0.5", "Blur 0.5"), ("blur_1", "Blur 1.0"),
                       ("jpeg_70", "JPEG 70"), ("jpeg_30", "JPEG 30")):
        row = records["test"]["results"][key]
        for cell, value in zip(t.add_row().cells, (label, f"{row['baseline']['metrics']['accuracy']:.3%}",
                                                f"{row['cnn']['metrics']['accuracy']:.3%}")):
            cell.text = value
    add_caption("Table 2. Accuracy on the same 20,000 test images under each fixed condition.")
    doc.add_paragraph(words["robustness"])
    add_picture(error_figure, 6.9)
    add_caption("Figure 6. First four saved errors per model (baseline top, CNN bottom); all shown are fake predicted real.")
    doc.add_paragraph(words["errors"])
    add_heading("Discussion and responsible use")
    doc.add_paragraph(words["discussion"])
    doc.add_paragraph(words["acknowledgment"])
    doc.add_paragraph(f"References: [1] A. Krizhevsky, CIFAR-10 (2009), {CIFAR}. "
                      f"[2] J. J. Bird and A. Lotfi, CIFAKE, IEEE Access (2024), {PAPER}. "
                      f"[3] CIFAKE dataset, Kaggle, {DATA}.")
    doc.save(target)
    return target


def main() -> None:
    records = load()
    loss_figure = make_loss_figure()
    confusion_figure = make_confusion_figure(records)
    error_figure = make_error_figure()
    words = prose(records)
    print(pdf_report(records, words, loss_figure, confusion_figure, error_figure))
    print(docx_report(records, words, loss_figure, confusion_figure, error_figure))


if __name__ == "__main__":
    main()
