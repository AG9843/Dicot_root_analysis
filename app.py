import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Legume Root Analyzer", layout="wide")
st.title("Legume Root Analyzer")
st.write(
    "Analyze one scanned root image, or a whole folder of images. Enter the "
    "calibration and noise thresholds, choose the region, then click **Analyze**."
)

IMAGE_TYPES = ["tif", "tiff", "png", "jpg", "jpeg"]


# =============================================================================
# ORIGINAL TRL METHOD (unchanged; noise threshold is now user-settable)
# =============================================================================
def calculate_total_length(skeleton, noise_threshold=1):
    num_components, labels, stats, centroids = cv2.connectedComponentsWithStats(skeleton)
    total_length = 0
    for i in range(1, num_components):
        if stats[i, cv2.CC_STAT_AREA] > noise_threshold:
            component = (labels == i).astype(np.uint8)
            total_length += calculate_component_length(component)
    return total_length


def calculate_component_length(component):
    coords = np.column_stack(np.where(component > 0))
    length = 0
    for j in range(len(coords) - 1):
        dx = abs(coords[j+1][0] - coords[j][0])
        dy = abs(coords[j+1][1] - coords[j][1])
        if dx == 1 and dy == 1:
            length += 1.4142
        else:
            length += 1
    return length


# =============================================================================
# ORIGINAL SA / RV / AD METHOD (unchanged; noise is now user-settable)
# =============================================================================
def calculate_sa_rv_ad(skeleton_image, binary_image, pixel_size_cm, noise=250):
    num_components, labels, stats, centroids = cv2.connectedComponentsWithStats(skeleton_image)
    length = stats[:, cv2.CC_STAT_AREA]
    length = list(sorted(length))
    if len(length) < 2:                      # original: assert len(length) >= 2
        return None
    total_length = 0
    TRL = None
    for i, length in enumerate(length[:-1]):
        if length > noise:
            total_length += length
            TRL = total_length
    if TRL is None:                          # original would crash here
        return None

    distance_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)
    diameter_sum = 0
    surface_area = 0
    total_area = 0
    for y in range(skeleton_image.shape[0]):
        for x in range(skeleton_image.shape[1]):
            if skeleton_image[y, x] > 0:
                radius = distance_transform[y, x] * pixel_size_cm
                area = np.pi * radius * radius
                total_area += area
                circumference = 2 * np.pi * radius
                surface_area += circumference
                diameter = 2 * radius
                diameter_sum += diameter
    SA = surface_area * pixel_size_cm
    RV = total_area * pixel_size_cm
    average_diameter = diameter_sum / TRL
    return SA, RV, average_diameter


# =============================================================================
# ORIGINAL IMAGE PROCESSING (unchanged, wrapped so both modes share it)
# =============================================================================
def process_roi(roi, pixel_size_cm, trl_noise, ad_noise):
    image = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    image = cv2.bitwise_not(image)
    blur = cv2.medianBlur(image, 5)
    ret3, binary_image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ret3, image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    skeleton_image = cv2.ximgproc.thinning(image)

    TRL_cm = calculate_total_length(skeleton_image, trl_noise) * pixel_size_cm
    result = calculate_sa_rv_ad(skeleton_image, binary_image, pixel_size_cm, ad_noise)
    return TRL_cm, result, binary_image, skeleton_image


# =============================================================================
# Web app helpers (deployment only)
# =============================================================================
def decode_image(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@st.cache_data
def load_image(data: bytes):
    return decode_image(data)


def to_preview(img, max_side=900):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_AREA)
    return small.copy(), scale


def draw_roi(img, x0, y0, x1, y1):
    preview, scale = to_preview(img)
    cv2.rectangle(preview,
                  (int(x0 * scale), int(y0 * scale)),
                  (max(int(x1 * scale) - 1, 0), max(int(y1 * scale) - 1, 0)),
                  (0, 200, 0), 3)
    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


def pct_box(w, h, left, right, top, bottom):
    return (int(w * left / 100), int(h * top / 100),
            int(w * right / 100), int(h * bottom / 100))


# =============================================================================
# Settings shared by both modes
# =============================================================================
mode = st.radio("Mode", ["Single image", "Folder (multiple images)"], horizontal=True)

PX_PER_CM = st.number_input("Calibration: pixels per cm",
                            min_value=0.0, value=157.0, step=1.0, format="%.4f")

c1, c2 = st.columns(2)
TRL_NOISE = c1.number_input(
    "TRL noise threshold (pixels)", min_value=0, value=1, step=1,
    help="Skeleton segments with this many pixels or fewer are ignored for TRL.")
AD_NOISE = c2.number_input(
    "SA/RV/AD noise threshold (pixels)", min_value=0, value=250, step=1,
    help="Skeleton segments with this many pixels or fewer are ignored in the "
         "length used to compute average diameter.")


def get_pixel_size():
    if PX_PER_CM <= 0:
        st.error("Calibration must be greater than 0.")
        st.stop()
    return 1 / PX_PER_CM


# =============================================================================
# MODE 1: single image (same behaviour as before)
# =============================================================================
if mode == "Single image":
    uploaded = st.file_uploader("Root image", type=IMAGE_TYPES)
    if uploaded is None:
        st.info("Upload an image to begin.")
        st.stop()

    img = load_image(uploaded.getvalue())
    if img is None:
        st.error("Could not read this image. Try TIFF, PNG or JPG.")
        st.stop()
    h, w = img.shape[:2]

    st.subheader("Region of interest")
    x0, x1 = st.slider("Left and right edges (pixels)", 0, w, (0, w))
    y0, y1 = st.slider("Top and bottom edges (pixels)", 0, h, (0, h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        st.error("The selected region is too small.")
        st.stop()
    st.image(draw_roi(img, x0, y0, x1, y1),
             caption="Green box = region that will be analyzed")

    if st.button("Analyze", type="primary"):
        pixel_size_cm = get_pixel_size()
        with st.spinner("Analyzing... large images can take a minute."):
            roi = img[y0:y1, x0:x1]
            TRL_cm, result, binary_image, skeleton_image = process_roi(
                roi, pixel_size_cm, TRL_NOISE, AD_NOISE)

        if result is None:
            st.error(f"No root segments longer than {AD_NOISE} skeleton pixels "
                     "were found, so SA, RV and AD can't be calculated.")
            st.metric("Total root length (TRL)", f"{TRL_cm:.4f} cm")
            st.stop()
        SA, RV, average_diameter = result

        st.subheader("Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total root length (TRL)", f"{TRL_cm:.4f} cm")
        m2.metric("Surface area (SA)", f"{SA:.4f} cm²")
        m3.metric("Average diameter (AD)", f"{average_diameter:.4f} cm")
        m4.metric("Root volume (RV)", f"{RV:.4f} cm³")

        skel_vis = cv2.dilate(skeleton_image, np.ones((3, 3), np.uint8))
        overlay = roi.copy()
        overlay[skel_vis > 0] = (0, 0, 255)
        i1, i2 = st.columns(2)
        i1.image(to_preview(binary_image)[0], caption="Binary image (Otsu)")
        i2.image(cv2.cvtColor(to_preview(overlay)[0], cv2.COLOR_BGR2RGB),
                 caption="Skeleton (red)")

        csv = (
            "file,px_per_cm,trl_noise_px,ad_noise_px,roi_x,roi_y,roi_w,roi_h,"
            "TRL_cm,SA_cm2,AD_cm,RV_cm3\n"
            f"{uploaded.name},{PX_PER_CM},{TRL_NOISE},{AD_NOISE},"
            f"{x0},{y0},{x1 - x0},{y1 - y0},"
            f"{TRL_cm:.6f},{SA:.6f},{average_diameter:.6f},{RV:.6f}\n"
        )
        st.download_button("Download results (CSV)", csv,
                           file_name=f"{os.path.splitext(uploaded.name)[0]}_results.csv",
                           mime="text/csv")

# =============================================================================
# MODE 2: folder of images
# =============================================================================
else:
    files = st.file_uploader(
        "Select the folder containing the root images", type=IMAGE_TYPES,
        accept_multiple_files="directory",
        help="All TIFF/PNG/JPG files in the folder (and subfolders) are uploaded.")
    if not files:
        st.info("Select a folder to begin.")
        st.stop()

    files = sorted(files, key=lambda f: f.name)
    st.write(f"**{len(files)} images** found.")

    st.subheader("Region of interest (applied to every image)")
    st.caption("Images may differ in size, so the region is set as a percentage "
               "of each image's width and height. Leave at 0–100 to analyze the "
               "full image.")
    left, right = st.slider("Left and right edges (% of width)", 0, 100, (0, 100))
    top, bottom = st.slider("Top and bottom edges (% of height)", 0, 100, (0, 100))
    if right - left < 1 or bottom - top < 1:
        st.error("The selected region is too small.")
        st.stop()

    first = load_image(files[0].getvalue())
    if first is not None:
        fh, fw = first.shape[:2]
        st.image(draw_roi(first, *pct_box(fw, fh, left, right, top, bottom)),
                 caption=f"Preview on {files[0].name}. Green box = region analyzed")

    COLS = ["file", "status", "px_per_cm", "trl_noise_px", "ad_noise_px",
            "roi_x", "roi_y", "roi_w", "roi_h",
            "TRL_cm", "SA_cm2", "AD_cm", "RV_cm3"]

    if st.button("Analyze all", type="primary"):
        pixel_size_cm = get_pixel_size()
        rows = []
        progress = st.progress(0.0, text="Starting...")
        for k, f in enumerate(files):
            progress.progress(k / len(files),
                              text=f"Analyzing {f.name} ({k + 1}/{len(files)})")
            row = {"file": f.name, "px_per_cm": PX_PER_CM,
                   "trl_noise_px": TRL_NOISE, "ad_noise_px": AD_NOISE}
            try:
                img = decode_image(f.getvalue())
                if img is None:
                    row["status"] = "could not read image"
                    rows.append(row)
                    continue
                h, w = img.shape[:2]
                x0, y0, x1, y1 = pct_box(w, h, left, right, top, bottom)
                row.update(roi_x=x0, roi_y=y0, roi_w=x1 - x0, roi_h=y1 - y0)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    row["status"] = "region too small"
                    rows.append(row)
                    continue

                TRL_cm, result, _, _ = process_roi(
                    img[y0:y1, x0:x1], pixel_size_cm, TRL_NOISE, AD_NOISE)
                row["TRL_cm"] = TRL_cm
                if result is None:
                    row["status"] = (f"no segments > {AD_NOISE} px; "
                                     "SA/RV/AD not calculated")
                else:
                    SA, RV, average_diameter = result
                    row.update(SA_cm2=SA, AD_cm=average_diameter, RV_cm3=RV,
                               status="ok")
            except Exception as e:
                row["status"] = f"error: {e}"
            rows.append(row)
        progress.progress(1.0, text=f"Done: {len(files)} images analyzed")
        st.session_state["batch_df"] = pd.DataFrame(rows, columns=COLS)

    # Results are kept in session state so they survive the rerun
    # that happens when the CSV is downloaded.
    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        st.subheader("Results")
        n_ok = int((df["status"] == "ok").sum())
        st.write(f"{n_ok} of {len(df)} images fully analyzed.")
        st.dataframe(df, hide_index=True)
        st.download_button(
            "Download all results (CSV)",
            df.to_csv(index=False, float_format="%.6f"),
            file_name="batch_results.csv", mime="text/csv")
