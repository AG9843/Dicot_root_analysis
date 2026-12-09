import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="Legume Root Analyzer", layout="wide")
st.title("Legume Root Analyzer")
st.write(
    "Upload a scanned root image, enter the calibration, choose the region to "
    "analyze, then click **Analyze**."
)


# =============================================================================
# ORIGINAL TRL METHOD (unchanged)
# =============================================================================
def calculate_total_length(skeleton):
    num_components, labels, stats, centroids = cv2.connectedComponentsWithStats(skeleton)
    total_length = 0
    noise_threshold = 1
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
# ORIGINAL SA / RV / AD METHOD (unchanged)
# =============================================================================
def calculate_sa_rv_ad(skeleton_image, binary_image, pixel_size_cm):
    num_components, labels, stats, centroids = cv2.connectedComponentsWithStats(skeleton_image)
    length = stats[:, cv2.CC_STAT_AREA]
    length = list(sorted(length))
    if len(length) < 2:                      # original: assert len(length) >= 2
        return None
    total_length = 0
    noise = 250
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
# Web app (deployment only)
# =============================================================================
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


uploaded = st.file_uploader("Root image", type=["tif", "tiff", "png", "jpg", "jpeg"])
PX_PER_CM = st.number_input("Calibration: pixels per cm",
                            min_value=0.0, value=157.0, step=1.0, format="%.4f")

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

preview, scale = to_preview(img)
cv2.rectangle(preview,
              (int(x0 * scale), int(y0 * scale)),
              (max(int(x1 * scale) - 1, 0), max(int(y1 * scale) - 1, 0)),
              (0, 200, 0), 3)
st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
         caption="Green box = region that will be analyzed")

if st.button("Analyze", type="primary"):
    if PX_PER_CM <= 0:
        st.error("Calibration must be greater than 0.")
        st.stop()
    pixel_size_cm = (1 / PX_PER_CM)

    with st.spinner("Analyzing... large images can take a minute."):
        roi = img[y0:y1, x0:x1]

        # ---- original image processing (unchanged) ----
        image = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        image = cv2.bitwise_not(image)
        blur = cv2.medianBlur(image, 5)
        ret3, binary_image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ret3, image = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        skeleton_image = cv2.ximgproc.thinning(image)

        # ---- traits ----
        TRL_cm = calculate_total_length(skeleton_image) * pixel_size_cm
        result = calculate_sa_rv_ad(skeleton_image, binary_image, pixel_size_cm)

    if result is None:
        st.error("No root segments longer than 250 skeleton pixels were found, "
                 "so SA, RV and AD can't be calculated for this region.")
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
        "file,px_per_cm,roi_x,roi_y,roi_w,roi_h,"
        "TRL_cm,SA_cm2,AD_cm,RV_cm3\n"
        f"{uploaded.name},{PX_PER_CM},{x0},{y0},{x1 - x0},{y1 - y0},"
        f"{TRL_cm:.6f},{SA:.6f},{average_diameter:.6f},{RV:.6f}\n"
    )
    st.download_button("Download results (CSV)", csv,
                       file_name=f"{uploaded.name}_results.csv", mime="text/csv")
