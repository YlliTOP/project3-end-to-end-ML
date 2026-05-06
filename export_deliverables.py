from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "deliverables"


RESULTS = [
    ["Metric", "Baseline", "Improved"],
    ["IoU", "0.4096", "0.4530"],
    ["Precision", "0.5859", "0.6495"],
    ["Recall", "0.5826", "0.6022"],
    ["F1", "0.5808", "0.6222"],
    ["MAE", "0.2652", "0.2300"],
    ["Inference time/image", "32.20 ms", "47.69 ms"],
]


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=base["Title"],
            alignment=TA_CENTER,
            fontSize=24,
            leading=30,
            spaceAfter=18,
        )
    )
    base.add(
        ParagraphStyle(
            name="Heading",
            parent=base["Heading1"],
            fontSize=16,
            leading=20,
            spaceBefore=12,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            name="Body",
            parent=base["BodyText"],
            fontSize=10.5,
            leading=15,
            alignment=TA_LEFT,
            spaceAfter=7,
        )
    )
    base.add(
        ParagraphStyle(
            name="ProjectBullet",
            parent=base["Body"],
            leftIndent=16,
            firstLineIndent=-10,
        )
    )
    return base


def result_table(width: float) -> Table:
    table = Table(RESULTS, colWidths=[width * 0.42, width * 0.29, width * 0.29])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b7b7b7")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def add_bullets(story, items, style):
    for item in items:
        story.append(Paragraph(f"- {item}", style["ProjectBullet"]))


def add_image_if_exists(story, path: Path, width: float, caption: str, style):
    if path.exists():
        story.append(Paragraph(caption, style["Body"]))
        story.append(Image(str(path), width=width, height=width * 0.25))
        story.append(Spacer(1, 0.15 * inch))


def build_report() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    style = styles()
    doc = SimpleDocTemplate(
        str(OUT_DIR / "report.pdf"),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    width = letter[0] - 1.3 * inch
    story = []

    story.append(Paragraph("Salient Object Detection From Scratch", style["TitleCenter"]))
    story.append(Paragraph("Project #3: End-to-End ML/DL Project", style["Body"]))
    story.append(Paragraph("Framework: PyTorch | Dataset size: 1000 image/mask pairs | Image size: 128 x 128", style["Body"]))

    story.append(Paragraph("1. Background", style["Heading"]))
    story.append(Paragraph("Salient Object Detection identifies the visually dominant region in an image and produces a pixel-level mask. Unlike traditional object detection, the goal is not to classify every object, but to segment the area that most naturally attracts human attention.", style["Body"]))

    story.append(Paragraph("2. Dataset and Preprocessing", style["Heading"]))
    story.append(Paragraph("The dataset contains 1000 image/mask pairs. Images and masks were matched by filename stem, resized to 128 x 128, normalized to the 0-1 range, and split into train, validation, and test sets.", style["Body"]))
    add_bullets(story, ["Train: 700 samples", "Validation: 150 samples", "Test: 150 samples", "Augmentations: horizontal flip, random crop-resize, brightness variation"], style)

    story.append(Paragraph("3. Model Architecture", style["Heading"]))
    story.append(Paragraph("The model is a from-scratch CNN encoder-decoder for binary saliency segmentation. The encoder extracts spatial features using convolution blocks and max pooling. The decoder restores the spatial resolution using transposed convolutions.", style["Body"]))
    add_bullets(story, ["Input: RGB image, 3 x 128 x 128", "Encoder: 4 convolution + ReLU + MaxPooling stages", "Decoder: 4 ConvTranspose2D upsampling stages", "Output: 1-channel saliency logit map", "Inference activation: Sigmoid"], style)

    story.append(Paragraph("4. Training Logic", style["Heading"]))
    story.append(Paragraph("Training used a custom PyTorch loop with forward pass, loss computation, backward pass, optimizer update, validation after each epoch, early stopping, and checkpoint saving.", style["Body"]))
    add_bullets(story, ["Loss: Binary Cross-Entropy + 0.5 * (1 - soft IoU)", "Optimizer: Adam", "Learning rate: 1e-3", "Checkpoint resume: model state, optimizer state, epoch, validation loss, and history"], style)

    story.append(PageBreak())
    story.append(Paragraph("5. Evaluation Results", style["Heading"]))
    story.append(result_table(width))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("The improved model performed better than the baseline on all segmentation quality metrics. IoU increased from 0.4096 to 0.4530, and F1-score improved from 0.5808 to 0.6222. Precision also increased, showing fewer false-positive salient regions. MAE decreased from 0.2652 to 0.2300, meaning the predicted masks were closer to the ground truth. The tradeoff was slower inference time.", style["Body"]))

    story.append(Paragraph("6. Experiments", style["Heading"]))
    exp_table = Table(
        [["Experiment", "Change", "Result"], ["Baseline", "Plain CNN encoder-decoder", "IoU = 0.4096, F1 = 0.5808"], ["Improved", "BatchNorm + Dropout", "IoU = 0.4530, F1 = 0.6222"]],
        colWidths=[width * 0.25, width * 0.42, width * 0.33],
    )
    exp_table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(exp_table)

    story.append(PageBreak())
    story.append(Paragraph("7. Visual Results", style["Heading"]))
    story.append(Paragraph("Each generated visualization contains the input image, ground-truth mask, predicted saliency mask, and overlay. The predictions are useful for checking whether the model is focusing on the dominant object and for identifying failure cases such as blurry boundaries or background clutter.", style["Body"]))
    add_image_if_exists(story, ROOT / "runs" / "baseline" / "evaluation" / "sample_00.png", width, "Baseline example:", style)
    add_image_if_exists(story, ROOT / "runs" / "improved" / "evaluation" / "sample_00.png", width, "Improved example:", style)
    add_image_if_exists(story, ROOT / "runs" / "improved" / "evaluation" / "sample_01.png", width, "Additional improved example:", style)

    story.append(Paragraph("8. Learnings", style["Heading"]))
    add_bullets(story, ["Preprocessing and mask alignment are critical for segmentation tasks.", "Visual inspection helps catch dataset and prediction issues quickly.", "BatchNorm and Dropout improved generalization in this experiment.", "Training from scratch at 128 x 128 produced usable but sometimes blurry masks."], style)

    story.append(Paragraph("9. Conclusion", style["Heading"]))
    story.append(Paragraph("This project demonstrates a complete deep learning workflow for Salient Object Detection, including dataset preparation, augmentation, model design from scratch, custom training, checkpointing, evaluation, visualization, and interactive demo inference.", style["Body"]))

    doc.build(story)


def slide_doc(path: Path):
    return SimpleDocTemplate(
        str(path),
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.35 * inch,
        bottomMargin=0.35 * inch,
    )


def slide_title(text, style):
    return Paragraph(text, ParagraphStyle("SlideTitle", parent=style["Heading1"], fontSize=26, leading=30, textColor=colors.HexColor("#1f4e79"), spaceAfter=16))


def build_slides() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    style = styles()
    doc = slide_doc(OUT_DIR / "slides.pdf")
    width = landscape(letter)[0] - 0.9 * inch
    story = []

    story.append(slide_title("Slide 1: Problem", style))
    story.append(Paragraph("Salient Object Detection predicts the most visually important object region in an image as a binary mask.", style["Body"]))
    story.append(Paragraph("Unlike object detection, the goal is not to classify every object. The model focuses on the dominant region that attracts attention.", style["Body"]))

    story.append(PageBreak())
    story.append(slide_title("Slide 2: Pipeline", style))
    story.append(Paragraph("Dataset pairs -> preprocessing -> augmentation -> CNN encoder-decoder -> BCE + IoU loss -> evaluation -> demo.", style["Body"]))
    add_bullets(story, ["Dataset used: 1000 image/mask pairs", "Train: 700", "Validation: 150", "Test: 150"], style)

    story.append(PageBreak())
    story.append(slide_title("Slide 3: Model", style))
    add_bullets(story, ["4 convolution + pooling encoder stages", "Bottleneck convolution block", "4 transposed-convolution decoder stages", "1-channel sigmoid saliency output", "Adam optimizer, learning rate 1e-3", "Loss: BCE + 0.5 * (1 - IoU)"], style)

    story.append(PageBreak())
    story.append(slide_title("Slide 4: Results", style))
    story.append(result_table(width * 0.8))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("The improved model achieved better IoU, Precision, Recall, F1, and MAE. The main tradeoff was slower inference time.", style["Body"]))

    story.append(PageBreak())
    story.append(slide_title("Slide 5: Demo and Learnings", style))
    story.append(Paragraph("Demo: upload image -> saliency mask -> overlay -> inference time.", style["Body"]))
    add_bullets(story, ["Baseline: 32.20 ms/image", "Improved: 47.69 ms/image", "Built an end-to-end image segmentation pipeline", "Visualized predictions to debug model behavior", "BatchNorm and Dropout improved segmentation quality"], style)
    add_image_if_exists(story, ROOT / "runs" / "improved" / "evaluation" / "sample_00.png", width * 0.75, "Demo-style visualization:", style)

    doc.build(story)


if __name__ == "__main__":
    build_report()
    build_slides()
    print(f"Created {OUT_DIR / 'report.pdf'}")
    print(f"Created {OUT_DIR / 'slides.pdf'}")
