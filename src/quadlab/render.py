"""Offscreen rendering of recorded runs: MuJoCo (EGL/OSMesa) with a matplotlib fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _frame_indices(t: np.ndarray, fps: float, t0: float, t1: float | None) -> np.ndarray:
    t1 = float(t[-1]) if t1 is None else min(t1, float(t[-1]))
    targets = np.arange(t0, t1, 1.0 / fps)
    return np.clip(np.searchsorted(t, targets), 0, len(t) - 1)


def mujoco_frames(
    xml: str,
    log: dict[str, np.ndarray],
    fps: float = 30,
    width: int = 640,
    height: int = 360,
    camera: str = "track",
    t0: float = 0.0,
    t1: float | None = None,
) -> list[np.ndarray]:
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width)
    frames = []
    for k in _frame_indices(log["t"], fps, t0, t1):
        data.qpos[0:3] = log["pos"][k]
        data.qpos[3:7] = log["quat"][k]
        data.qpos[7:19] = log["q"][k]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())
    renderer.close()
    return frames


def matplotlib_frames(
    log: dict[str, np.ndarray],
    fps: float = 15,
    width: int = 640,
    height: int = 360,
    t0: float = 0.0,
    t1: float | None = None,
) -> list[np.ndarray]:
    """Stick-figure fallback when no OpenGL context is available."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = []
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_subplot(projection="3d")
    for k in _frame_indices(log["t"], fps, t0, t1):
        ax.cla()
        pts = log["points"][k]
        c = log["pos"][k]
        for i in range(4):
            leg = pts[4 * i : 4 * i + 4]
            ax.plot(leg[:, 0], leg[:, 1], leg[:, 2], "-o", color="#29335c", ms=2)
        hips = pts[0::4]
        ring = hips[[0, 1, 3, 2, 0]]
        ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color="#e4572e", lw=3)
        ax.set_xlim(c[0] - 0.5, c[0] + 0.5)
        ax.set_ylim(c[1] - 0.5, c[1] + 0.5)
        ax.set_zlim(0, 0.6)
        ax.set_box_aspect((1, 1, 0.6))
        fig.canvas.draw()
        rgba = fig.canvas.buffer_rgba()  # type: ignore[attr-defined]
        buf = np.asarray(rgba)[:, :, :3].copy()
        frames.append(buf)
    plt.close(fig)
    return frames


def render(
    xml: str,
    log: dict[str, np.ndarray],
    fps: float = 30,
    width: int = 640,
    height: int = 360,
    camera: str = "track",
    t0: float = 0.0,
    t1: float | None = None,
) -> tuple[list[np.ndarray], str]:
    """Render with MuJoCo if an offscreen GL context works, otherwise with matplotlib."""
    try:
        return mujoco_frames(xml, log, fps, width, height, camera, t0, t1), "mujoco"
    except Exception:  # pragma: no cover - depends on the GL stack of the machine
        return matplotlib_frames(log, min(fps, 15), width, height, t0, t1), "matplotlib"


def save_gif(frames: list[np.ndarray], path: Path, fps: float, colors: int = 128) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).quantize(colors=colors, method=Image.Quantize.MEDIANCUT) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path


def save_mp4(frames: list[np.ndarray], path: Path, fps: float) -> Path | None:
    try:
        import imageio.v2 as imageio
    except ImportError:  # pragma: no cover
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(
            path,
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=8,
            pixelformat="yuv420p",
            ffmpeg_params=["-movflags", "+faststart"],
        ) as w:
            for f in frames:
                w.append_data(f)  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - ffmpeg missing
        return None
    return path
