
import os
from typing import Optional, Sequence, Tuple, Union

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless server backend
import matplotlib.pyplot as plt

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


ArrayLike = Union[np.ndarray, "torch.Tensor"]


def to_numpy(x: Optional[ArrayLike]) -> Optional[np.ndarray]:
    """Convert torch.Tensor to numpy.ndarray safely."""
    if x is None:
        return None
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def ensure_dir(path: str) -> None:
    """Create parent directory for a file path."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def filter_valid_boxes(boxes: Optional[ArrayLike]) -> np.ndarray:
    """
    Remove padded boxes and keep the first 7 dims.

    Args:
        boxes: [N, 7] or [N, >=8], usually [x, y, z, dx, dy, dz, yaw, label].

    Returns:
        valid_boxes: [M, 7]
    """
    boxes = to_numpy(boxes)
    if boxes is None or boxes.size == 0:
        return np.zeros((0, 7), dtype=np.float32)

    boxes = boxes.astype(np.float32)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)

    if boxes.shape[1] < 7:
        raise ValueError(f"boxes should have at least 7 dims, got shape={boxes.shape}")

    # Remove zero-padding GT boxes. For valid boxes, size dims should be positive.
    valid_mask = np.linalg.norm(boxes[:, 3:6], axis=1) > 1e-6
    boxes = boxes[valid_mask]

    return boxes[:, :7]


def filter_pred_boxes(
    pred_boxes: Optional[ArrayLike],
    pred_scores: Optional[ArrayLike] = None,
    score_thresh: float = 0.1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Filter predicted boxes by score threshold.

    Args:
        pred_boxes: [N, 7]
        pred_scores: [N]
        score_thresh: keep boxes with score >= score_thresh.

    Returns:
        pred_boxes: [M, 7]
        pred_scores: [M] or None
    """
    pred_boxes = to_numpy(pred_boxes)
    pred_scores = to_numpy(pred_scores)

    if pred_boxes is None or pred_boxes.size == 0:
        return np.zeros((0, 7), dtype=np.float32), None

    pred_boxes = pred_boxes.astype(np.float32)
    if pred_boxes.ndim == 1:
        pred_boxes = pred_boxes.reshape(1, -1)

    if pred_boxes.shape[1] < 7:
        raise ValueError(f"pred_boxes should have at least 7 dims, got shape={pred_boxes.shape}")

    pred_boxes = pred_boxes[:, :7]

    if pred_scores is not None:
        pred_scores = pred_scores.astype(np.float32).reshape(-1)
        keep = pred_scores >= score_thresh
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]

    return pred_boxes, pred_scores


def extract_points_from_batch(
    points: ArrayLike,
    batch_idx: int = 0,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """
    Extract current sample points from batch_dict['points'].

    Supports:
        1) [N, 5+] = [batch_idx, x, y, z, ...]
        2) [N, 4+] = [x, y, z, ...]

    Args:
        points: point tensor/array.
        batch_idx: sample index in batch.
        batch_size: used to robustly decide whether first column is batch index.

    Returns:
        cur_points_xyz: [M, 3]
    """
    points = to_numpy(points).astype(np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"points should be [N, >=3], got shape={points.shape}")

    has_batch_col = False
    if points.shape[1] >= 4 and batch_size is not None:
        first_col = points[:, 0]
        # OpenPCDet points usually have integer batch_idx in first column.
        has_batch_col = (
            np.nanmin(first_col) >= 0
            and np.nanmax(first_col) < batch_size
            and np.allclose(first_col, np.round(first_col), atol=1e-3)
        )

    if has_batch_col:
        cur_points = points[points[:, 0].astype(np.int64) == int(batch_idx), 1:4]
    else:
        cur_points = points[:, :3]

    return cur_points.astype(np.float32)


def boxes_to_bev_corners(boxes3d: ArrayLike) -> np.ndarray:
    """
    Convert 3D boxes to BEV 4-corners.

    Args:
        boxes3d: [N, 7], [x, y, z, dx, dy, dz, yaw]

    Returns:
        corners: [N, 4, 2]
    """
    boxes3d = to_numpy(boxes3d).astype(np.float32)
    if boxes3d.size == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)

    x = boxes3d[:, 0]
    y = boxes3d[:, 1]
    dx = boxes3d[:, 3]
    dy = boxes3d[:, 4]
    yaw = boxes3d[:, 6]

    local_corners = np.stack(
        [
            np.stack([ dx / 2.0,  dy / 2.0], axis=1),
            np.stack([ dx / 2.0, -dy / 2.0], axis=1),
            np.stack([-dx / 2.0, -dy / 2.0], axis=1),
            np.stack([-dx / 2.0,  dy / 2.0], axis=1),
        ],
        axis=1,
    )  # [N, 4, 2]

    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    rot = np.stack(
        [
            np.stack([cos_yaw, -sin_yaw], axis=1),
            np.stack([sin_yaw,  cos_yaw], axis=1),
        ],
        axis=1,
    )  # [N, 2, 2]

    corners = np.einsum("nij,nkj->nki", rot, local_corners)
    centers = np.stack([x, y], axis=1)[:, None, :]
    corners = corners + centers

    return corners.astype(np.float32)


def _draw_boxes_bev(
    ax,
    boxes3d: np.ndarray,
    color: str,
    linewidth: float = 1.4,
    label: Optional[str] = None,
    scores: Optional[np.ndarray] = None,
    show_score: bool = False,
) -> None:
    """Draw 3D boxes in BEV plane."""
    if boxes3d is None or len(boxes3d) == 0:
        return

    corners = boxes_to_bev_corners(boxes3d)

    for i, box in enumerate(corners):
        box_closed = np.concatenate([box, box[0:1]], axis=0)
        cur_label = label if i == 0 else None

        ax.plot(
            box_closed[:, 0],
            box_closed[:, 1],
            color=color,
            linewidth=linewidth,
            label=cur_label,
        )

        # heading line: center -> front edge center
        center = box.mean(axis=0)
        front_center = (box[0] + box[1]) / 2.0
        ax.plot(
            [center[0], front_center[0]],
            [center[1], front_center[1]],
            color=color,
            linewidth=linewidth,
        )

        if show_score and scores is not None and i < len(scores):
            ax.text(
                center[0],
                center[1],
                f"{scores[i]:.2f}",
                color=color,
                fontsize=6,
                ha="center",
                va="center",
            )


class Viewer:
    """
    Minimal headless viewer for LiDAR BEV visualization.

    This class keeps a similar interface to the original viewer.py:
        - add_points(...)
        - add_3D_boxes(...)
        - save_3D(...)

    Important:
        save_3D() here saves a BEV PNG, not an interactive 3D window.
        It is designed for servers without GUI.
    """

    def __init__(
        self,
        box_type: str = "OpenPCDet",
        bg: Tuple[int, int, int] = (255, 255, 255),
        xlim: Tuple[float, float] = (0, 72),
        ylim: Tuple[float, float] = (-40, 40),
        dpi: int = 200,
        figsize: Tuple[float, float] = (10, 10),
    ):
        if box_type != "OpenPCDet":
            raise NotImplementedError(
                "This simplified viewer only supports OpenPCDet boxes: "
                "[x, y, z, dx, dy, dz, yaw]."
            )
        self.box_type = box_type
        self.bg = np.array(bg, dtype=np.float32) / 255.0
        self.xlim = xlim
        self.ylim = ylim
        self.dpi = dpi
        self.figsize = figsize

        self.points = None
        self.points_color = "gray"
        self.points_size = 0.2
        self.points_alpha = 0.6
        self.scatter_field = None
        self.scatter_cmap = "viridis"

        self.box_items = []

    def add_points(
        self,
        points: ArrayLike,
        radius: float = 1.0,
        color: Union[str, Tuple[int, int, int]] = "gray",
        scatter_filed: Optional[ArrayLike] = None,
        scatter_field: Optional[ArrayLike] = None,
        alpha: float = 0.6,
        color_map_name: str = "viridis",
        **kwargs,
    ) -> None:
        """
        Add LiDAR points.

        Args:
            points: [N, 3] or [N, >=3]
            radius: point size in matplotlib scatter.
            color: default color if no scatter field is used.
            scatter_filed/scatter_field: optional scalar values for coloring.
        """
        points = to_numpy(points).astype(np.float32)
        self.points = points[:, :3]
        self.points_size = float(radius)
        self.points_alpha = float(alpha)
        self.scatter_cmap = color_map_name
        self.scatter_field = to_numpy(scatter_field if scatter_field is not None else scatter_filed)

        if isinstance(color, tuple) and len(color) == 3:
            # support original RGB 0-255 tuple
            if max(color) > 1:
                self.points_color = np.array(color, dtype=np.float32) / 255.0
            else:
                self.points_color = color
        else:
            self.points_color = color

    def add_3D_boxes(
        self,
        boxes: Optional[ArrayLike] = None,
        box_info: Optional[Sequence[str]] = None,
        color: str = "blue",
        line_width: float = 1.4,
        show_box_info: bool = False,
        **kwargs,
    ) -> None:
        """
        Add 3D boxes in OpenPCDet format.

        Args:
            boxes: [N, 7], [x, y, z, dx, dy, dz, yaw]
            box_info: optional score text list.
            color: box color.
            line_width: line width.
            show_box_info: show text at box center.
        """
        if boxes is None:
            return
        boxes = to_numpy(boxes).astype(np.float32)
        if boxes.size == 0:
            return
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, -1)
        if boxes.shape[1] < 7:
            raise ValueError(f"boxes should have at least 7 dims, got shape={boxes.shape}")

        self.box_items.append(
            {
                "boxes": boxes[:, :7],
                "color": color,
                "line_width": line_width,
                "box_info": box_info,
                "show_box_info": show_box_info,
            }
        )

    def save_3D(self, save_path: str, title: str = "LiDAR BEV: GT vs Pred") -> None:
        """
        Save BEV visualization as PNG.

        The function name is kept as save_3D for compatibility with the old viewer,
        but the saved image is a top-down BEV visualization.
        """
        ensure_dir(save_path)

        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        fig.patch.set_facecolor(self.bg)
        ax.set_facecolor(self.bg)

        if self.points is not None and len(self.points) > 0:
            if self.scatter_field is not None:
                field = np.asarray(self.scatter_field).reshape(-1)
                if len(field) == len(self.points):
                    ax.scatter(
                        self.points[:, 0],
                        self.points[:, 1],
                        s=self.points_size,
                        c=field,
                        cmap=self.scatter_cmap,
                        alpha=self.points_alpha,
                        linewidths=0,
                    )
                else:
                    ax.scatter(
                        self.points[:, 0],
                        self.points[:, 1],
                        s=self.points_size,
                        c=self.points_color,
                        alpha=self.points_alpha,
                        linewidths=0,
                    )
            else:
                ax.scatter(
                    self.points[:, 0],
                    self.points[:, 1],
                    s=self.points_size,
                    c=self.points_color,
                    alpha=self.points_alpha,
                    linewidths=0,
                )

        for idx, item in enumerate(self.box_items):
            label = None
            color = item["color"]
            if idx == 0 and color in ["red", "r"]:
                label = "GT"
            elif idx == 1 and color in ["green", "lime", "g"]:
                label = "Pred"

            scores = None
            if item["box_info"] is not None:
                try:
                    scores = np.array([float(v) for v in item["box_info"]], dtype=np.float32)
                except Exception:
                    scores = None

            _draw_boxes_bev(
                ax=ax,
                boxes3d=item["boxes"],
                color=color,
                linewidth=item["line_width"],
                label=label,
                scores=scores,
                show_score=item["show_box_info"],
            )

        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X / m")
        ax.set_ylabel("Y / m")
        ax.set_title(title)
        ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.5)
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close(fig)

        print(f"[Saved] {save_path}")

    def clear(self) -> None:
        """Clear stored points and boxes."""
        self.points = None
        self.scatter_field = None
        self.box_items.clear()


def save_batch_lidar_pred_gt(
    batch_dict: dict,
    batch_idx: int = 0,
    save_path: str = "./vis_results/sample_0.png",
    score_thresh: float = 0.1,
    xlim: Tuple[float, float] = (0, 72),
    ylim: Tuple[float, float] = (-40, 40),
    show_score: bool = True,
) -> None:
    """
    Save LiDAR BEV visualization directly from model output batch_dict.

    Required keys:
        batch_dict['points']
        batch_dict['gt_boxes']
        batch_dict['pred_dicts']

    Pred boxes come from post_processing():
        batch_dict['pred_dicts'][batch_idx]['pred_boxes']
        batch_dict['pred_dicts'][batch_idx]['pred_scores']
    """
    if "lidar_points" not in batch_dict:
        raise KeyError("batch_dict must contain 'lidar_points'.")
    if "gt_boxes" not in batch_dict:
        raise KeyError("batch_dict must contain 'gt_boxes'.")
    if "pred_dicts" not in batch_dict:
        raise KeyError("batch_dict must contain 'pred_dicts'. Run post_processing first.")

    batch_size = int(batch_dict.get("batch_size", 1))

    points = extract_points_from_batch(
        points=batch_dict["lidar_points"],
        batch_idx=batch_idx,
        batch_size=batch_size,
    )

    gt_boxes = filter_valid_boxes(batch_dict["gt_boxes"][batch_idx])

    pred_dict = batch_dict["pred_dicts"][batch_idx]
    pred_boxes, pred_scores = filter_pred_boxes(
        pred_boxes=pred_dict.get("pred_boxes", None),
        pred_scores=pred_dict.get("pred_scores", None),
        score_thresh=score_thresh,
    )

    viewer = Viewer(
        box_type="OpenPCDet",
        xlim=xlim,
        ylim=ylim,
    )

    viewer.add_points(
        points,
        radius=0.2,
        color="gray",
        scatter_field=points[:, 2] if points.shape[1] >= 3 else None,
        alpha=0.65,
        color_map_name="viridis",
    )

    viewer.add_3D_boxes(
        gt_boxes,
        color="red",
        line_width=1.4,
        show_box_info=False,
    )

    pred_info = None
    if pred_scores is not None:
        pred_info = [f"{s:.2f}" for s in pred_scores]

    viewer.add_3D_boxes(
        pred_boxes,
        color="lime",
        line_width=1.4,
        box_info=pred_info,
        show_box_info=show_score,
    )

    viewer.save_3D(save_path)
