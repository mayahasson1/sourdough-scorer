import json
import os
import tempfile
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image, ImageOps

from src.analyzer import extract_simplified_curves
from src.preprocessor import preprocess_input_image
from src.scorer import (
    apply_cut_overrides,
    export_printable_stencil_pdf,
    is_closed_loop,
    prepare_loaf_cuts,
    render_scoring_guide,
    render_step_by_step_frame,
)
from src.simulator import render_baked_loaf

GALLERY_DIR = Path("gallery")
GALLERY_META_PATH = GALLERY_DIR / "captions.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

st.set_page_config(
    page_title="Sourdough Scorer | Lame Guide, Editor & Baker Mode",
    page_icon="🍞",
    layout="wide",
)

st.title("🍞 Sourdough Scorer — Lame Guide, Cut Editor & Baker Mode")
st.caption(
    "Extract scoring paths from digital illustrations, PDFs, or phone photos of hand-drawn sketches."
)


def _load_gallery_captions() -> dict[str, str]:
    if GALLERY_META_PATH.exists():
        try:
            return json.loads(GALLERY_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@st.cache_data(show_spinner=False)
def _load_oriented_gallery_image(path_str: str, mtime: float) -> Image.Image:
    with Image.open(path_str) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        oriented.thumbnail((1400, 1400))
        return oriented


def _build_default_rows(plan: dict) -> list[dict]:
    rows: list[dict] = []
    for idx, (curve, c_type) in enumerate(plan["ordered_cuts"], start=1):
        rows.append(
            {
                "id": idx,
                "active": True,
                "cut_type": "Deep (35°)" if c_type == "deep" else "Shallow (90°)",
                "reverse": False,
                "order": idx,
                "length": int(round(curve["length"])),
                "geometry": "Closed Loop" if is_closed_loop(curve["points"]) else "Open Stroke",
            }
        )
    return rows


# --- Sidebar: Shared Geometry & Extraction Settings ---
with st.sidebar:
    st.header("1. Input Source & Photo Cleanup")

    input_mode = st.radio(
        "Source Type",
        options=["digital", "photo"],
        format_func=lambda m: "Digital Illustration / PDF" if m == "digital" else "📷 Phone Photo / Paper Sketch",
        index=0,
    )

    if input_mode == "photo":
        rotate_deg = st.selectbox(
            "Rotate Photo",
            options=[0, 90, 180, 270],
            format_func=lambda d: f"{d}°",
            index=0,
        )
        ink_sensitivity = st.slider(
            "Shadow & Pencil Threshold",
            min_value=6,
            max_value=28,
            value=16,
            step=1,
            help="Lower values pick up faint pencil lines; higher values ignore dark paper shadows.",
        )
        with st.expander("✂️ Trim Photo Edges (Crop)", expanded=False):
            crop_top = st.slider("Top Margin (%)", 0, 40, 0, 2) / 100.0
            crop_bottom = st.slider("Bottom Margin (%)", 0, 40, 0, 2) / 100.0
            crop_left = st.slider("Left Margin (%)", 0, 40, 0, 2) / 100.0
            crop_right = st.slider("Right Margin (%)", 0, 40, 0, 2) / 100.0
        crop_margins = (crop_top, crop_bottom, crop_left, crop_right)
    else:
        rotate_deg = 0
        ink_sensitivity = 12
        crop_margins = (0.0, 0.0, 0.0, 0.0)

    st.divider()
    st.header("2. Loaf & Extraction Settings")

    loaf_type = st.radio(
        "Loaf Shape",
        options=["batard", "boule"],
        format_func=lambda x: "Batard (Oval)" if x == "batard" else "Boule (Round)",
        index=0,
    )

    margin_pct = st.slider(
        "Safe Scoring Margin (%)",
        min_value=70,
        max_value=90,
        value=82,
        step=1,
    )

    min_length = st.slider(
        "Minimum Stroke Length (px)",
        min_value=10,
        max_value=80,
        value=30,
        step=5,
    )

    epsilon_ratio = st.slider(
        "Curve Smoothing (RDP Epsilon)",
        min_value=0.002,
        max_value=0.025,
        value=0.005,
        step=0.001,
        format="%.3f",
    )

    show_skeleton = st.checkbox("Show Intermediate Stages in Scoring Tab", value=True)

# --- Input Selection ---
uploaded_file = st.file_uploader(
    "Upload a drawing or phone photo of a hand-drawn sketch (PNG, JPG, WEBP, or PDF)",
    type=["png", "jpg", "jpeg", "webp", "pdf"],
)

sample_options = {
    "Leaf Illustration (samples/leaf.pdf)": "samples/leaf.pdf",
    "Wheat Ear (samples/wheat_ear.png)": "samples/wheat_ear.png",
}
selected_sample_label = st.selectbox(
    "Or test with a built-in sample:",
    options=list(sample_options.keys()),
)

input_path: str | None = None
input_id: str = ""
temp_dir_obj: tempfile.TemporaryDirectory | None = None

if uploaded_file is not None:
    temp_dir_obj = tempfile.TemporaryDirectory()
    suffix = Path(uploaded_file.name).suffix or ".png"
    tmp_input = os.path.join(temp_dir_obj.name, f"upload{suffix}")
    with open(tmp_input, "wb") as f:
        f.write(uploaded_file.getbuffer())
    input_path = tmp_input
    input_id = f"upload:{uploaded_file.name}:{uploaded_file.size}"
else:
    candidate = sample_options[selected_sample_label]
    if os.path.exists(candidate):
        input_path = candidate
        input_id = f"sample:{candidate}"

if input_path is None:
    st.info("Upload a drawing or sketch photo above to generate your scoring guide.")
    st.stop()

try:
    prepared_gray, skeleton = preprocess_input_image(
        input_path,
        input_mode=input_mode,
        rotate_deg=rotate_deg,
        crop_margins=crop_margins,
        ink_sensitivity=ink_sensitivity,
    )
    curves = extract_simplified_curves(
        skeleton,
        min_length=float(min_length),
        epsilon_ratio=float(epsilon_ratio),
    )

    base_plan = prepare_loaf_cuts(
        curves,
        skeleton.shape,
        loaf_type=loaf_type,
        margin_ratio=margin_pct / 100.0,
    )

    extraction_sig = (
        input_id,
        input_mode,
        rotate_deg,
        crop_margins,
        ink_sensitivity,
        loaf_type,
        margin_pct,
        min_length,
        round(epsilon_ratio, 4),
    )
    if st.session_state.get("extraction_sig") != extraction_sig:
        st.session_state["extraction_sig"] = extraction_sig
        st.session_state["cut_overrides"] = _build_default_rows(base_plan)
        st.session_state["baker_step"] = 0

    current_rows = st.session_state["cut_overrides"]
    active_plan = apply_cut_overrides(base_plan, current_rows)

    tab_guide, tab_editor, tab_baker, tab_bake, tab_inspiration = st.tabs(
        [
            "📐 Scoring Guide",
            "✂️ Cut Editor",
            "🧑‍🍳 Baker Mode (Step-by-Step)",
            "🔥 Baking Simulation",
            "✨ Scoring Inspiration",
        ]
    )

    with tab_editor:
        st.subheader("Interactive Cut Editor")
        st.caption(
            "Customize cut types, flip blade directions, toggle individual cuts on/off, or reorder the sequence. Changes update all other tabs automatically."
        )

        top_bar_l, top_bar_r = st.columns([3, 1])
        with top_bar_l:
            m1, m2, m3 = st.columns(3)
            m1.metric("Active Cuts", len(active_plan["ordered_cuts"]))
            m2.metric("Deep Expansion (35°)", len(active_plan["expansion"]))
            m3.metric("Shallow Decorative (90°)", len(active_plan["decorative"]))
        with top_bar_r:
            if st.button("↩️ Reset All Edits", width="stretch"):
                st.session_state["cut_overrides"] = _build_default_rows(base_plan)
                st.session_state["baker_step"] = 0
                st.rerun()

        ed_left, ed_right = st.columns([1.05, 1.25])

        with ed_right:
            st.markdown("**Cut Table (Click any cell to edit)**")
            edited_rows = st.data_editor(
                current_rows,
                key=f"editor_{hash(extraction_sig)}",
                hide_index=True,
                width="stretch",
                height=520,
                disabled=["id", "length", "geometry"],
                column_config={
                    "id": st.column_config.NumberColumn("Orig #", width="small"),
                    "active": st.column_config.CheckboxColumn("Active", width="small"),
                    "cut_type": st.column_config.SelectboxColumn(
                        "Cut Type",
                        options=["Shallow (90°)", "Deep (35°)"],
                        required=True,
                        width="medium",
                    ),
                    "reverse": st.column_config.CheckboxColumn("Reverse Dir", width="small"),
                    "order": st.column_config.NumberColumn(
                        "Order", min_value=1, max_value=200, step=1, width="small"
                    ),
                    "length": st.column_config.NumberColumn("Length (px)", width="small"),
                    "geometry": st.column_config.TextColumn("Shape", width="small"),
                },
            )
            if edited_rows != current_rows:
                st.session_state["cut_overrides"] = edited_rows
                st.rerun()

        active_plan = apply_cut_overrides(base_plan, st.session_state["cut_overrides"])

        if not active_plan["ordered_cuts"]:
            with ed_left:
                st.warning("No active cuts selected. Enable at least one cut in the table.")
        else:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as out_guide:
                guide_png_path = out_guide.name

            render_scoring_guide(
                curves,
                skeleton.shape,
                guide_png_path,
                loaf_type=loaf_type,
                margin_ratio=margin_pct / 100.0,
                custom_plan=active_plan,
            )
            with open(guide_png_path, "rb") as f:
                guide_bytes = f.read()
            os.remove(guide_png_path)

            with ed_left:
                st.markdown("**Live Annotated Preview**")
                st.image(guide_bytes)

    if not active_plan["ordered_cuts"]:
        for t in (tab_guide, tab_baker, tab_bake):
            with t:
                st.warning("No active cuts selected. Enable at least one cut in the Cut Editor tab.")
    else:
        with tab_guide:
            if show_skeleton and input_mode == "photo":
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.subheader("1. Shadow-Removed Sketch")
                    st.image(prepared_gray)
                with c2:
                    st.subheader("2. Extracted 1px Skeleton")
                    st.image(cv2.bitwise_not(skeleton))
                with c3:
                    st.subheader(f"3. Scoring Guide ({len(active_plan['ordered_cuts'])} cuts)")
                    st.image(guide_bytes)
                    st.download_button(
                        label="⬇️ Download Scoring Guide (PNG)",
                        data=guide_bytes,
                        file_name=f"scoring_guide_{loaf_type}.png",
                        mime="image/png",
                    )
            elif show_skeleton:
                cols = st.columns(2)
                with cols[0]:
                    st.subheader("1. Extracted 1px Skeleton")
                    st.image(cv2.bitwise_not(skeleton))
                with cols[1]:
                    st.subheader(f"2. Scoring Guide ({len(active_plan['ordered_cuts'])} active cuts)")
                    st.image(guide_bytes)
                    st.download_button(
                        label="⬇️ Download Scoring Guide (PNG)",
                        data=guide_bytes,
                        file_name=f"scoring_guide_{loaf_type}.png",
                        mime="image/png",
                    )
            else:
                st.subheader(f"Scoring Guide ({len(active_plan['ordered_cuts'])} active cuts)")
                st.image(guide_bytes)
                st.download_button(
                    label="⬇️ Download Scoring Guide (PNG)",
                    data=guide_bytes,
                    file_name=f"scoring_guide_{loaf_type}.png",
                    mime="image/png",
                )

        with tab_baker:
            st.subheader("Step-by-Step Kitchen Scoring Assistant & 1:1 Stencil")
            total_cuts = len(active_plan["ordered_cuts"])
            curr_step = max(0, min(st.session_state.get("baker_step", 0), total_cuts - 1))
            st.session_state["baker_step"] = curr_step

            dim_cols = st.columns([1, 1, 2])
            with dim_cols[0]:
                default_w = 22.0 if loaf_type == "boule" else 16.0
                loaf_width_cm = st.number_input(
                    "Loaf Width / Diameter (cm)",
                    min_value=10.0,
                    max_value=20.0,
                    value=min(default_w, 20.0),
                    step=0.5,
                    help="Max 20 cm so the 1:1 stencil fits on standard A4 paper.",
                )
            with dim_cols[1]:
                if loaf_type == "boule":
                    loaf_length_cm = loaf_width_cm
                    st.number_input(
                        "Loaf Length (cm)",
                        value=loaf_length_cm,
                        disabled=True,
                    )
                else:
                    loaf_length_cm = st.number_input(
                        "Loaf Length (cm)",
                        min_value=12.0,
                        max_value=27.5,
                        value=25.0,
                        step=0.5,
                    )

            nav_c1, nav_c2, nav_c3, nav_c4 = st.columns([1, 1, 1, 3])
            with nav_c1:
                if st.button("⬅️ Previous", disabled=(curr_step == 0), width="stretch"):
                    st.session_state["baker_step"] = curr_step - 1
                    st.rerun()
            with nav_c2:
                if st.button("Next ➡️", disabled=(curr_step >= total_cuts - 1), width="stretch"):
                    st.session_state["baker_step"] = curr_step + 1
                    st.rerun()
            with nav_c3:
                if st.button("🔄 Restart", width="stretch"):
                    st.session_state["baker_step"] = 0
                    st.rerun()
            with nav_c4:
                st.progress((curr_step + 1) / total_cuts, text=f"Progress: Cut {curr_step + 1} of {total_cuts}")

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as out_step:
                step_png_path = out_step.name

            step_info = render_step_by_step_frame(
                active_plan,
                curr_step,
                step_png_path,
                width_cm=float(loaf_width_cm),
                length_cm=float(loaf_length_cm),
            )
            with open(step_png_path, "rb") as f:
                step_bytes = f.read()
            os.remove(step_png_path)

            baker_left, baker_right = st.columns([1.2, 1.0])
            with baker_left:
                st.image(step_bytes)

            with baker_right:
                is_deep = step_info["cut_type"] == "deep"
                badge = "🔴 DEEP EXPANSION SLASH" if is_deep else "🔵 SHALLOW DECORATIVE CUT"
                st.markdown(f"### Step {step_info['step_num']} / {step_info['total_steps']}")
                st.markdown(f"**{badge}**")

                c_a, c_b = st.columns(2)
                c_a.metric("Blade Angle", "35° (angled)" if is_deep else "90° (perpendicular)")
                c_b.metric("Target Depth", "10–15 mm" if is_deep else "2–3 mm")

                c_c, c_d = st.columns(2)
                c_c.metric("Physical Length", f"{step_info['length_cm']:.1f} cm")
                c_d.metric("Stroke Direction", step_info["direction_text"])

                if is_deep:
                    st.info(
                        "Hold the lame at ~35° almost parallel to the dough surface and pull decisively from start to arrow tip so an ear lifts during baking."
                    )
                else:
                    st.info(
                        "Hold the blade straight (90°) and lightly score just through the floured skin without dragging the dough."
                    )

                st.divider()
                st.markdown("**🖨️ 1:1 Physical Paper Stencil (A4 PDF)**")
                st.caption(
                    "Download a true-to-scale PDF matching your exact loaf dimensions in centimeters, complete with a 10 cm calibration ruler."
                )

                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as out_pdf:
                    stencil_pdf_path = out_pdf.name

                export_printable_stencil_pdf(
                    active_plan,
                    stencil_pdf_path,
                    width_cm=float(loaf_width_cm),
                    length_cm=float(loaf_length_cm),
                )
                with open(stencil_pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                os.remove(stencil_pdf_path)

                st.download_button(
                    label=f"📄 Download 1:1 Stencil PDF ({loaf_width_cm:.1f} × {loaf_length_cm:.1f} cm)",
                    data=pdf_bytes,
                    file_name=f"sourdough_stencil_1to1_{loaf_type}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

        with tab_bake:
            st.subheader("Oven Spring & Crust Simulation")
            ctrl_cols = st.columns(4)
            with ctrl_cols[0]:
                oven_spring_pct = st.slider(
                    "Oven Spring / Ear Open (%)",
                    min_value=0,
                    max_value=100,
                    value=65,
                    step=5,
                )
            with ctrl_cols[1]:
                bake_darkness_pct = st.slider(
                    "Crust Caramelization (%)",
                    min_value=10,
                    max_value=100,
                    value=55,
                    step=5,
                )
            with ctrl_cols[2]:
                flour_dusting_pct = st.slider(
                    "Flour Dusting (%)",
                    min_value=0,
                    max_value=100,
                    value=70,
                    step=5,
                )
            with ctrl_cols[3]:
                ear_dir = st.radio(
                    "Blade Tilt / Ear Side",
                    options=["right", "left"],
                    format_func=lambda d: "Right Ear (35°)" if d == "right" else "Left Ear (35°)",
                    horizontal=True,
                )

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as out_baked:
                baked_png_path = out_baked.name

            render_baked_loaf(
                curves,
                skeleton.shape,
                baked_png_path,
                loaf_type=loaf_type,
                margin_ratio=margin_pct / 100.0,
                oven_spring=oven_spring_pct / 100.0,
                bake_darkness=bake_darkness_pct / 100.0,
                flour_dusting=flour_dusting_pct / 100.0,
                ear_direction=ear_dir,
                custom_plan=active_plan,
            )
            with open(baked_png_path, "rb") as f:
                baked_bytes = f.read()
            os.remove(baked_png_path)

            compare_cols = st.columns(2)
            with compare_cols[0]:
                st.markdown("**Before Baking (Scoring Plan)**")
                st.image(guide_bytes)
            with compare_cols[1]:
                st.markdown("**After Baking (Simulated Loaf)**")
                st.image(baked_bytes)
                st.download_button(
                    label="⬇️ Download Baked Preview (PNG)",
                    data=baked_bytes,
                    file_name=f"baked_preview_{loaf_type}.png",
                    mime="image/png",
                )

    with tab_inspiration:
        st.subheader("Baked Sourdough Inspiration Gallery")
        st.caption(
            "Real sourdough loaves baked and scored by Maya — explore different scoring patterns and crust results."
        )

        GALLERY_DIR.mkdir(parents=True, exist_ok=True)
        captions_map = _load_gallery_captions()
        gallery_files = sorted(
            [p for p in GALLERY_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: p.name.lower(),
        )

        if not gallery_files:
            st.info(
                "Add sourdough loaf photos into the `gallery/` folder in the project directory to display them here as inspiration."
            )
        else:
            grid_cols = st.columns(3)
            for idx, img_path in enumerate(gallery_files):
                col = grid_cols[idx % 3]
                caption = captions_map.get(
                    img_path.name,
                    img_path.stem.replace("_", " ").replace("-", " ").title(),
                )
                with col:
                    photo = _load_oriented_gallery_image(str(img_path), img_path.stat().st_mtime)
                    st.image(photo, caption=caption, width="stretch")

except ValueError as err:
    st.warning(f"Could not extract valid scoring cuts: {err}")
except Exception as err:
    st.error(f"Processing error: {err}")
finally:
    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()