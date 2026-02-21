"""
Visualize the Waveshare OS02G10 stereo camera setup on the SO-101 arm.

Usage:
    py -3.12 view_cameras.py

Opens the MuJoCo interactive viewer with camera frustums drawn, then
renders a side-by-side stereo preview to stereo_preview.png.
"""

import pathlib
import numpy as np
import mujoco
import mujoco.viewer

XML = pathlib.Path(__file__).parent / "so101.xml"


def main():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data  = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # ── Interactive viewer with camera frustums ──────────────────────────────
    print("Opening viewer  (close window to continue to image render)")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Show camera frustums in the scene
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True

        # Start from a good vantage point to see the base cameras
        viewer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance  = 0.6
        viewer.cam.azimuth   = 150
        viewer.cam.elevation = -25
        viewer.sync()

        while viewer.is_running():
            viewer.sync()

    # ── Offscreen render from each camera ────────────────────────────────────
    print("Rendering stereo pair …")
    renderer = mujoco.Renderer(model, height=270, width=480)  # 1/4 res preview

    renderer.update_scene(data, camera="cam_left")
    left = renderer.render()

    renderer.update_scene(data, camera="cam_right")
    right = renderer.render()

    # Side-by-side (matches native 3840x1080 combined output format)
    combined = np.concatenate([left, right], axis=1)

    out = pathlib.Path(__file__).parent / "stereo_preview.png"
    try:
        from PIL import Image
        Image.fromarray(combined).save(out)
        print(f"Saved  {out}")
    except ImportError:
        # Fallback: write raw PPM (no extra deps)
        h, w = combined.shape[:2]
        with open(out.with_suffix(".ppm"), "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(combined.tobytes())
        print(f"Saved  {out.with_suffix('.ppm')}  (PIL not installed, wrote PPM)")

    # ── Depth pass from left camera ──────────────────────────────────────────
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="cam_left")
    depth = renderer.render()   # float32 (H, W), metres
    print(f"Depth render OK  —  min={depth.min():.3f}m  max={depth[depth < 1e9].max():.3f}m")


if __name__ == "__main__":
    main()
