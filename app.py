import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="Legume Root Analyzer", layout="wide")
st.title("Legume Root Analyzer")
st.write(
    "Upload a scanned root image, enter the calibration, choose the region to "
    "analyze, then click **Analyze**."
)


@st.cache_data
def load_image(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def to_preview(img, max_side=900):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_AREA)
    return small.copy(), scale


# ---- user inputs -----------------------------------------------------------
uploaded = st.file_uploader("Root image", type=["tif", "tiff", "png", "jpg", "jpeg"])

c1, c2 = st.columns(2)
px_per_cm = c1.number_input("Calibration: pixels per cm",
                            min_value=0.0, value=157.0, step=1.0)
noise = c2.number_input("Noise filter: ignore skeleton pieces shorter than (pixels)",
                        min_value=0, value=250, step=10)

if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

img = load_image(uploaded.getvalue())
if img is None:
    st.error("Could not read this image. Try TIFF, PNG or JPG.")
    st.stop()
h, w = img.shape[:2]

# ---- ROI selection ----------------------------------------------------------
st.subheader("Region of interest")
x0, x1 = st.slider("Left and right edges (pixels)", 0, w, (0, w))
y0, y1 = st.slider("Top and bottom edges (pixels)", 0, h, (0, h))

if x1 - x0 < 2 or y1 - y0 < 2:
    st.error("The selected region is too small.")
    st.stop()

preview, scale = to_preview(img)
cv2.rectangle(preview,
              (int(x0 * scale), int(y0 * scale)),
              (max(int(x1 * scale) - 1, 0), max(int(y1 * scale) - 1, 0)),
              (0, 200, 0), 3)
st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
         caption="Green box = region that will be analyzed")

# ---- analysis ---------------------------------------------------------------
if st.button("Analyze", type="primary"):
    if px_per_cm <= 0:
        st.error("Calibration must be greater than 0.")
        st.stop()

    with st.spinner("Analyzing..."):
        roi = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)
        blur = cv2.medianBlur(gray, 5)
        _, binary_image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, tri_image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        skeleton_image = cv2.ximgproc.thinning(tri_image)

        # Total root length in skeleton pixels (same logic as the original script)
        _, _, stats, _ = cv2.connectedComponentsWithStats(skeleton_image)
        lengths = sorted(stats[:, cv2.CC_STAT_AREA])
        if len(lengths) < 2:
            st.error("No roots detected in the selected region.")
            st.stop()
        TRL = sum(int(l) for l in lengths[:-1] if l > noise)
        if TRL == 0:
            st.error("No root segments longer than the noise filter. Try a lower value.")
            st.stop()

        distance_transform = cv2.distanceTransform(binary_image, cv2.DIST_L2, 5)
        pixel_size_cm = 1.0 / px_per_cm

        # Same math as the original pixel loops, vectorized
        radius = distance_transform[skeleton_image > 0] * pixel_size_cm
        SA = float(np.sum(2 * np.pi * radius) * pixel_size_cm)
        RV = float(np.sum(np.pi * radius ** 2) * pixel_size_cm)
        average_diameter = float(np.sum(2 * radius) / TRL)
        total_length_cm = TRL * pixel_size_cm

    st.subheader("Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Surface area", f"{SA:.4f} cm²")
    m2.metric("Root volume", f"{RV:.4f} cm³")
    m3.metric("Average diameter", f"{average_diameter:.4f} cm")
    m4.metric("Total root length", f"{total_length_cm:.2f} cm")

    skel_vis = cv2.dilate(skeleton_image, np.ones((3, 3), np.uint8))
    overlay = roi.copy()
    overlay[skel_vis > 0] = (0, 0, 255)

    i1, i2 = st.columns(2)
    i1.image(to_preview(binary_image)[0], caption="Binary image (Otsu)")
    i2.image(cv2.cvtColor(to_preview(overlay)[0], cv2.COLOR_BGR2RGB),
             caption="Detected skeleton (red)")

    csv = (
        "file,px_per_cm,roi_x,roi_y,roi_w,roi_h,noise_px,"
        "surface_area_cm2,root_volume_cm3,avg_diameter_cm,total_length_cm\n"
        f"{uploaded.name},{px_per_cm},{x0},{y0},{x1 - x0},{y1 - y0},{noise},"
        f"{SA:.6f},{RV:.6f},{average_diameter:.6f},{total_length_cm:.6f}\n"
    )
    st.download_button("Download results (CSV)", csv,
                       file_name=f"{uploaded.name}_results.csv", mime="text/csv")