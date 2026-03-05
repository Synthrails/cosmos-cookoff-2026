"""
Visualization utilities for the grounding pipeline.

Draws bounding boxes, segmentation masks, depth maps, and combined views
for verifying each pipeline stage.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from perception.cosmos_grounder import DetectedObject, GroundingResult

# Color scheme by role (BGR for OpenCV, RGB for PIL)
ROLE_COLORS_RGB = {
    "Effector":    (0, 128, 255),   # Blue
    "Target":      (0, 255, 0),     # Green
    "Receptacle":  (0, 255, 255),   # Cyan
    "Obstacle":    (255, 0, 0),     # Red
    "Unknown":     (255, 165, 0),   # Orange
}


def draw_bounding_boxes(
    image: Image.Image,
    objects: list[DetectedObject],
    line_width: int = 3,
    font_size: int = 16,
) -> Image.Image:
    """Draw labeled bounding boxes on an image.

    Args:
        image: RGB PIL Image.
        objects: List of DetectedObject with pixel-coordinate bboxes.
        line_width: Box outline thickness.
        font_size: Label font size.

    Returns:
        New PIL Image with boxes and labels drawn.
    """
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except (IOError, OSError):
            font = ImageFont.load_default()

    for obj in objects:
        color = ROLE_COLORS_RGB.get(obj.role, ROLE_COLORS_RGB["Unknown"])
        x1, y1, x2, y2 = obj.bbox

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Draw label with background
        label = f"{obj.role}: {obj.object_name}"
        text_bbox = draw.textbbox((x1, y1 - font_size - 4), label, font=font)
        # Shift label below if it would go above image
        label_y = y1 - font_size - 6
        if label_y < 0:
            label_y = y2 + 2
            text_bbox = draw.textbbox((x1, label_y), label, font=font)

        draw.rectangle(
            [text_bbox[0] - 2, text_bbox[1] - 2, text_bbox[2] + 2, text_bbox[3] + 2],
            fill=color,
        )
        draw.text(
            (text_bbox[0], text_bbox[1]),
            label,
            fill=(0, 0, 0),
            font=font,
        )

    return img


def save_grounding_visualization(
    image: Image.Image,
    result: GroundingResult,
    output_path: str,
    title: str = "",
) -> str:
    """Save a side-by-side visualization: original + bounding boxes.

    Args:
        image: Original RGB PIL Image.
        result: GroundingResult from the grounder.
        output_path: Path to save the output image.
        title: Optional title for the figure.

    Returns:
        Path to the saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    boxed = draw_bounding_boxes(image, result.objects)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].imshow(np.array(image))
    axes[0].set_title("Original", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(np.array(boxed))
    axes[1].set_title("Grounded (Cosmos Reason 2)", fontsize=12)
    axes[1].axis("off")

    # Add legend for roles
    legend_text = "\n".join(
        f"{obj.role}: {obj.object_name} [{int(obj.bbox[0])},{int(obj.bbox[1])},{int(obj.bbox[2])},{int(obj.bbox[3])}]"
        for obj in result.objects
    )
    fig.text(
        0.5, -0.02, legend_text,
        ha="center", va="top", fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.3)
    plt.close()

    return output_path


def save_multi_camera_grounding(
    images: dict[str, Image.Image],
    results: dict[str, GroundingResult],
    output_path: str,
    title: str = "",
) -> str:
    """Save a grid visualization for multi-camera grounding results.

    Args:
        images: Dict of camera_name -> PIL Image.
        results: Dict of camera_name -> GroundingResult.
        output_path: Path to save the output image.
        title: Optional title.

    Returns:
        Path to the saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cameras = sorted(images.keys())
    n_cams = len(cameras)

    fig, axes = plt.subplots(2, n_cams, figsize=(6 * n_cams, 8), squeeze=False)

    for col, cam in enumerate(cameras):
        img = images[cam]
        short_name = cam.replace("observation.images.", "")

        # Top row: original
        axes[0][col].imshow(np.array(img))
        axes[0][col].set_title(f"{short_name} - Original", fontsize=10)
        axes[0][col].axis("off")

        # Bottom row: with bounding boxes
        if cam in results and results[cam].objects:
            boxed = draw_bounding_boxes(img, results[cam].objects)
            n_obj = len(results[cam].objects)
            axes[1][col].imshow(np.array(boxed))
            axes[1][col].set_title(f"{short_name} - {n_obj} objects", fontsize=10)
        else:
            axes[1][col].imshow(np.array(img))
            axes[1][col].set_title(f"{short_name} - No detections", fontsize=10)
        axes[1][col].axis("off")

    if title:
        fig.suptitle(title, fontsize=14, y=1.01)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


# ---------- Segmentation mask visualization ----------

# 20 distinct colors for instance masks
INSTANCE_COLORS = np.array([
    [0, 0, 0],         # 0: background (black)
    [31, 119, 180],    # 1: blue
    [255, 127, 14],    # 2: orange
    [44, 160, 44],     # 3: green
    [214, 39, 40],     # 4: red
    [148, 103, 189],   # 5: purple
    [140, 86, 75],     # 6: brown
    [227, 119, 194],   # 7: pink
    [127, 127, 127],   # 8: gray
    [188, 189, 34],    # 9: yellow-green
    [23, 190, 207],    # 10: cyan
    [255, 187, 120],   # 11: light orange
    [152, 223, 138],   # 12: light green
    [255, 152, 150],   # 13: light red
    [197, 176, 213],   # 14: light purple
    [196, 156, 148],   # 15: light brown
    [247, 182, 210],   # 16: light pink
    [199, 199, 199],   # 17: light gray
    [219, 219, 141],   # 18: light yellow
    [158, 218, 229],   # 19: light cyan
], dtype=np.uint8)


def overlay_masks(
    image: Image.Image,
    masks: list,
    alpha: float = 0.5,
) -> Image.Image:
    """Overlay color-coded segmentation masks on an image.

    Args:
        image: RGB PIL Image.
        masks: List of SegmentationMask objects.
        alpha: Mask transparency (0=invisible, 1=opaque).

    Returns:
        New PIL Image with masks overlaid.
    """
    img_np = np.array(image.convert("RGB")).copy()

    for i, seg_mask in enumerate(masks):
        color_idx = (i + 1) % len(INSTANCE_COLORS)
        color = INSTANCE_COLORS[color_idx]
        mask_bool = seg_mask.mask

        # Blend color onto image
        img_np[mask_bool] = (
            (1 - alpha) * img_np[mask_bool] + alpha * color
        ).astype(np.uint8)

        # Draw contour for clarity
        from scipy import ndimage
        contour = ndimage.binary_dilation(mask_bool, iterations=2) & ~mask_bool
        img_np[contour] = color

    return Image.fromarray(img_np)


def save_segmentation_visualization(
    image: Image.Image,
    seg_result,
    output_path: str,
    title: str = "",
) -> str:
    """Save a visualization: original | masks overlay | combined label map.

    Args:
        image: Original RGB PIL Image.
        seg_result: SegmentationResult from the SAM segmenter.
        output_path: Path to save the output image.
        title: Optional title.

    Returns:
        Path to the saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 1: Original image
    axes[0].imshow(np.array(image))
    axes[0].set_title("Original", fontsize=11)
    axes[0].axis("off")

    # Panel 2: Masks overlaid on image
    if seg_result.masks:
        overlaid = overlay_masks(image, seg_result.masks)
        axes[1].imshow(np.array(overlaid))
        # Add legend
        legend_lines = []
        for i, m in enumerate(seg_result.masks):
            color_idx = (i + 1) % len(INSTANCE_COLORS)
            c = INSTANCE_COLORS[color_idx] / 255.0
            legend_lines.append(
                plt.Line2D([0], [0], color=c, linewidth=4,
                           label=f"{m.role}: {m.object_name} ({m.score:.2f})")
            )
        axes[1].legend(handles=legend_lines, fontsize=7, loc="lower right",
                       framealpha=0.8)
    else:
        axes[1].imshow(np.array(image))
    axes[1].set_title("Segmentation Masks", fontsize=11)
    axes[1].axis("off")

    # Panel 3: Combined label map (each instance a different color)
    if seg_result.combined_mask is not None:
        n_instances = seg_result.combined_mask.max()
        cmap = mcolors.ListedColormap(
            INSTANCE_COLORS[:n_instances + 1] / 255.0
        )
        axes[2].imshow(seg_result.combined_mask, cmap=cmap,
                       interpolation="nearest")
    else:
        axes[2].imshow(np.zeros_like(np.array(image)[:, :, 0]))
    axes[2].set_title(f"Instance Labels ({len(seg_result.masks)} objects)", fontsize=11)
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=13, y=1.01)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


# ---------- Depth visualization ----------


def colorize_depth_for_viz(
    depth: np.ndarray,
    colormap: str = "turbo",
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Convert a float depth map to a colorized RGB uint8 image.

    Args:
        depth: [H, W] float32 depth map.
        colormap: Matplotlib colormap name.
        vmin: Min depth for normalization. None = auto.
        vmax: Max depth for normalization. None = auto.

    Returns:
        [H, W, 3] uint8 RGB image.
    """
    valid = depth[depth > 0] if (depth > 0).any() else depth.ravel()
    if vmin is None:
        vmin = float(valid.min())
    if vmax is None:
        vmax = float(valid.max())
    if vmax <= vmin:
        vmax = vmin + 1.0

    normalized = np.clip((depth - vmin) / (vmax - vmin), 0.0, 1.0)
    cmap = cm.get_cmap(colormap)
    colored = (cmap(normalized)[:, :, :3] * 255).astype(np.uint8)

    # Background (zero depth) → black
    colored[depth <= 0] = 0
    return colored


def save_depth_visualization(
    image: Image.Image,
    depth: np.ndarray,
    output_path: str,
    title: str = "",
    colormap: str = "turbo",
) -> str:
    """Save a side-by-side: original RGB | colorized depth.

    Args:
        image: Original RGB PIL Image.
        depth: [H, W] float32 depth map in meters.
        output_path: Path to save.
        title: Optional title.
        colormap: Matplotlib colormap.

    Returns:
        Path to saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    colored = colorize_depth_for_viz(depth, colormap=colormap)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].imshow(np.array(image))
    axes[0].set_title("Original RGB", fontsize=11)
    axes[0].axis("off")

    im = axes[1].imshow(colored)
    axes[1].set_title(
        f"Depth (range: {depth.min():.2f} – {depth.max():.2f} m)",
        fontsize=11,
    )
    axes[1].axis("off")

    # Add colorbar
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=depth.min(), vmax=depth.max()),
            cmap=colormap,
        ),
        ax=axes[1], fraction=0.046, pad=0.04,
    )
    cbar.set_label("Depth (m)", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=13, y=1.01)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


# ---------- Full pipeline 6-panel visualization ----------


def save_full_pipeline_visualization(
    image: Image.Image,
    grounded_obs,
    output_path: str,
    title: str = "",
    depth_colormap: str = "turbo",
    observation_mode: str = "depth_only",
    task_instruction: str | None = None,
    pi0_image_size: tuple[int, int] = (224, 224),
) -> str:
    """Save a visualization grid showing all pipeline stages + Pi-0 input.

    Row 1: Pipeline stages (Original RGB, Bounding boxes, Segmentation)
    Row 2: Depth stages (Raw depth, Masked depth, Grounded observation)
    Row 3 (if task_instruction provided): What Pi-0 sees
        - Panel 7: 224x224 resized grounded observation (actual model input)
        - Panel 8-9: Instruction text + detected objects summary

    Args:
        image: Original RGB PIL Image.
        grounded_obs: GroundedObservation from the pipeline.
        output_path: Path to save.
        title: Optional title.
        depth_colormap: Colormap for depth panels.
        observation_mode: "depth_only" or "hybrid", shown in panel 6 title.
        task_instruction: Task instruction string passed to Pi-0. If provided,
            adds a third row showing the exact Pi-0 input.
        pi0_image_size: (H, W) that Pi-0 resizes the observation to.

    Returns:
        Path to saved image.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    n_rows = 3 if task_instruction else 2
    fig, axes = plt.subplots(n_rows, 3, figsize=(24, 6 * n_rows))

    # Panel 1: Original RGB
    axes[0][0].imshow(np.array(image))
    axes[0][0].set_title("1. Original RGB", fontsize=12, fontweight="bold")
    axes[0][0].axis("off")

    # Panel 2: Bounding boxes
    if grounded_obs.grounding.objects:
        boxed = draw_bounding_boxes(image, grounded_obs.grounding.objects)
        axes[0][1].imshow(np.array(boxed))
        n_obj = len(grounded_obs.grounding.objects)
        axes[0][1].set_title(
            f"2. Bounding Boxes ({n_obj} objects)", fontsize=12, fontweight="bold",
        )
    else:
        axes[0][1].imshow(np.array(image))
        axes[0][1].set_title("2. Bounding Boxes (none)", fontsize=12, fontweight="bold")
    axes[0][1].axis("off")

    # Panel 3: Segmentation masks
    if grounded_obs.segmentation.masks:
        overlaid = overlay_masks(image, grounded_obs.segmentation.masks)
        axes[0][2].imshow(np.array(overlaid))
        n_masks = len(grounded_obs.segmentation.masks)
        # Legend
        legend_lines = []
        for i, m in enumerate(grounded_obs.segmentation.masks):
            color_idx = (i + 1) % len(INSTANCE_COLORS)
            c = INSTANCE_COLORS[color_idx] / 255.0
            legend_lines.append(
                plt.Line2D([0], [0], color=c, linewidth=4,
                           label=f"{m.role}: {m.object_name}")
            )
        axes[0][2].legend(handles=legend_lines, fontsize=7, loc="lower right",
                          framealpha=0.8)
        axes[0][2].set_title(
            f"3. Segmentation ({n_masks} masks)", fontsize=12, fontweight="bold",
        )
    else:
        axes[0][2].imshow(np.array(image))
        axes[0][2].set_title("3. Segmentation (none)", fontsize=12, fontweight="bold")
    axes[0][2].axis("off")

    # Panel 4: Raw depth
    raw_colored = colorize_depth_for_viz(grounded_obs.raw_depth, colormap=depth_colormap)
    axes[1][0].imshow(raw_colored)
    axes[1][0].set_title(
        f"4. Raw Depth ({grounded_obs.raw_depth.min():.1f}–{grounded_obs.raw_depth.max():.1f} m)",
        fontsize=12, fontweight="bold",
    )
    axes[1][0].axis("off")

    # Panel 5: Masked depth
    masked_colored = colorize_depth_for_viz(
        grounded_obs.masked_depth_raw, colormap=depth_colormap,
    )
    axes[1][1].imshow(masked_colored)
    fg_pixels = (grounded_obs.masked_depth_raw > 0).sum()
    total_pixels = grounded_obs.masked_depth_raw.size
    axes[1][1].set_title(
        f"5. Masked Depth ({100 * fg_pixels / total_pixels:.0f}% foreground)",
        fontsize=12, fontweight="bold",
    )
    axes[1][1].axis("off")

    # Panel 6: Final grounded observation
    axes[1][2].imshow(grounded_obs.grounded_depth)
    mode_label = "Hybrid (Depth+RGB)" if observation_mode == "hybrid" else "Depth Only"
    axes[1][2].set_title(
        f"6. Grounded Observation ({mode_label})", fontsize=12, fontweight="bold",
    )
    axes[1][2].axis("off")

    # Row 3: Pi-0 Input (what the model actually sees)
    if task_instruction:
        # Panel 7: 224x224 resized observation
        obs_pil = Image.fromarray(grounded_obs.grounded_depth)
        obs_resized = obs_pil.resize(
            (pi0_image_size[1], pi0_image_size[0]), Image.LANCZOS,
        )
        axes[2][0].imshow(np.array(obs_resized))
        axes[2][0].set_title(
            f"7. Pi-0 Observation ({pi0_image_size[0]}x{pi0_image_size[1]})",
            fontsize=12, fontweight="bold",
        )
        axes[2][0].axis("off")

        # Panel 8: Instruction text
        axes[2][1].axis("off")
        axes[2][1].set_title(
            "8. Pi-0 Instruction (text input)", fontsize=12, fontweight="bold",
        )
        axes[2][1].text(
            0.5, 0.6, f'"{task_instruction}"',
            ha="center", va="center", fontsize=14, style="italic",
            wrap=True, transform=axes[2][1].transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9),
        )

        # Panel 9: Detected objects summary
        axes[2][2].axis("off")
        axes[2][2].set_title(
            "9. Detected Objects", fontsize=12, fontweight="bold",
        )
        if grounded_obs.objects:
            obj_lines = []
            for o in grounded_obs.objects:
                obj_lines.append(f"  {o.role}: {o.object_name}")
            obj_text = "\n".join(obj_lines)
        else:
            obj_text = "  (none detected)"
        axes[2][2].text(
            0.5, 0.6, obj_text,
            ha="center", va="center", fontsize=13, family="monospace",
            transform=axes[2][2].transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcyan", alpha=0.9),
        )

    # Timing info
    if grounded_obs.timings:
        timing_str = " | ".join(
            f"{k}: {v:.1f}s" for k, v in grounded_obs.timings.items()
        )
        fig.text(
            0.5, 0.01, timing_str,
            ha="center", fontsize=10, family="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
        )

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.3)
    plt.close()

    return output_path
