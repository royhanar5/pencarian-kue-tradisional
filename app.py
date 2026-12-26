
import time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import timm
import cv2
import faiss
import streamlit as st
from PIL import Image
from torchvision import transforms

st.set_page_config(
    page_title="Pencarian Citra Kue Tradisional",
    page_icon="🍰",
    layout="wide",
)

# ============================================================
# 1. SETUP PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Folder output lokal untuk menyimpan indeks & hasil
OUT_DIR = BASE_DIR / "hasil_eksperimen"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for sub in ['runs', 'weights']:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = DEVICE == 'cuda'
IMG_SIZE = 224
SEED = 42

print(f"Menggunakan Device: {DEVICE}")


# ============================================================
# 3. TRANSFORMS & CLAHE
# ============================================================
NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
TF_EVAL = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), NORM])


class SimpleDS(torch.utils.data.Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        image_path = self.dataframe.iloc[index]["path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, 0


def apply_clahe(img):
    lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB))


def embed_all(model, paths):
    dataset_df = pd.DataFrame({"path": paths})
    dataset = SimpleDS(dataset_df, TF_EVAL)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    feats = []

    print("Mengekstrak fitur galeri...")

    model.eval()
    total_batches = len(loader)
    start_time = time.monotonic()

    with torch.inference_mode():
        for batch_number, (x, _) in enumerate(loader, start=1):
            x = x.to(DEVICE)
            f = model(x)
            f = torch.nn.functional.normalize(f, p=2, dim=1)
            feats.append(f.cpu().numpy())
            elapsed = time.monotonic() - start_time
            print(
                f"Progres ekstraksi fitur: {batch_number}/{total_batches} batch "
                f"({elapsed:.1f} detik)"
            )

    return np.concatenate(feats).astype("float32")


@st.cache_resource(show_spinner="Memuat model dan indeks pencarian...")
def load_retrieval_resources():
    gallery_path = OUT_DIR / "runs" / "gallery.csv"
    if not gallery_path.exists():
        raise FileNotFoundError(
            f"Metadata galeri tidak ditemukan: {gallery_path}"
        )

    gallery_df = pd.read_csv(gallery_path)
    galeri_paths = [
        str(BASE_DIR / Path(path))
        for path in gallery_df["path"].tolist()
    ]
    galeri_labels = gallery_df["label"].tolist()

    if not all(Path(path).exists() for path in galeri_paths):
        raise FileNotFoundError(
            "Ada gambar pada metadata galeri yang tidak ditemukan."
        )

    model_name = "vit_small_patch14_dinov2.lvd142m"
    weights_path = BASE_DIR / "weights" / "dinov2_vit_small_pretrained.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"Bobot model tidak ditemukan: {weights_path}")

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        img_size=IMG_SIZE,
    )
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model = model.eval().to(DEVICE)

    finetune_path = BASE_DIR / "weights" / "Skenario3_DINOv2.pt"
    if finetune_path.exists():
        state_dict = torch.load(finetune_path, map_location=DEVICE)
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if "head" not in key
        }
        model.load_state_dict(state_dict, strict=False)

    index_path = OUT_DIR / "runs" / "Skenario3_DINOv2.faiss"
    if index_path.exists():
        index = faiss.read_index(str(index_path))
    else:
        index = None

    if index is None or index.ntotal != len(galeri_paths):
        gal_embeddings = embed_all(model, galeri_paths)
        index = faiss.IndexFlatIP(gal_embeddings.shape[1])
        index.add(gal_embeddings)
        faiss.write_index(index, str(index_path))

    if index.ntotal != len(galeri_paths):
        raise ValueError("Jumlah indeks dan galeri tidak cocok.")

    return model, index, galeri_paths, galeri_labels


# ============================================================
# 5. CBIR FUNCTION
# ============================================================
def cari_kue(input_img, model, index, galeri_paths, galeri_labels):
    if input_img is None:
        return "Silakan unggah gambar terlebih dahulu.", []

    pil_img = input_img.convert("RGB")
    pil_img = apply_clahe(pil_img)

    tensor_img = TF_EVAL(pil_img).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        f = model(tensor_img)
        feat = f.cpu().numpy().astype('float32')
        feat = feat / np.linalg.norm(feat, axis=1, keepdims=True).clip(min=1e-12)

    D, I = index.search(feat, 5)

    hasil_gambar = []
    for idx, dist in zip(I[0], D[0]):
        hasil_gambar.append((
            galeri_paths[idx],
            f"{galeri_labels[idx]} ({dist:.3f})"
        ))

    labels_top = [galeri_labels[idx] for idx in I[0]]
    voting_counts = Counter(labels_top)
    pred_class, count_votes = voting_counts.most_common(1)[0]
    confidence_pct = (count_votes / 5) * 100

    output_info = f"{pred_class.upper().replace('_', ' ')} ({confidence_pct:.1f}% Keyakinan — {count_votes} dari 5 citra terdekat)"
    return output_info, hasil_gambar

# ============================================================
# 6. STREAMLIT INTERFACE
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

    .stApp { background: #ffffff; color: #211d1e; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1500px; padding: 1.5rem 5% 2.2rem; }
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    .navbar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 20px 0; border-bottom: 1px solid #f0eded; margin-bottom: 30px;
    }
    .brand { display: flex; align-items: center; gap: 11px; font-size: 15px; font-weight: 800; color: #211d1e; }
    .brand-icon {
        width: 38px; height: 38px; display: flex; align-items: center;
        justify-content: center; background: #d92d35; color: white;
        border-radius: 12px; font-size: 20px;
    }
    .nav-tag { color: #d92d35; background: #fff4f3; border-radius: 30px; padding: 9px 16px; font-size: 11px; font-weight: 800; }
    .eyebrow { color: #d92d35; font-size: 11px; font-weight: 800; letter-spacing: 2px; margin-bottom: 14px; }
    .hero-title { font-size: clamp(32px, 4.5vw, 56px); line-height: 1.12; font-weight: 800; color: #211d1e; margin: 0; }
    .hero-title span { color: #d92d35; font-family: 'DM Serif Display', serif; font-weight: 400; font-style: italic; }
    .hero-description { color: #858080; max-width: 560px; font-size: 14px; line-height: 1.9; margin-top: 18px; }
    .hero-visual {
        min-height: 260px; background: #fff1ef; border-radius: 45% 45% 35% 35%;
        display: flex; align-items: center; justify-content: center; font-size: 115px;
    }
    .section-divider { border-top: 1px solid #f0eded; margin: 20px 0 32px; }
    .section-number { color: #d92d35; font-size: 11px; font-weight: 800; letter-spacing: 2px; }
    .section-title { font-size: 26px; font-weight: 800; color: #211d1e; margin: 7px 0; }
    .section-description { color: #858080; font-size: 13px; margin-bottom: 20px; }
    [data-testid="stFileUploader"] {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 16px; padding: 12px;
    }
    .stButton > button {
        background: #d92d35; color: #ffffff; border: 0; border-radius: 13px;
        font-weight: 800; min-height: 50px;
    }
    .stButton > button:hover { background: #a91f28; color: #ffffff; border: 0; }
    .prediction-card {
        background: #fff5f4; border: 1px solid #f0d6d5; border-radius: 14px;
        padding: 18px 20px; color: #d92d35; font-size: 20px; font-weight: 800;
    }
    .footer-card {
        background: #fff5f4; border-radius: 17px; padding: 22px 25px;
        margin-top: 38px; color: #292323;
    }
    @media (max-width: 850px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .nav-tag { display: none; }
        .hero-visual { min-height: 190px; font-size: 90px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="navbar">
        <div class="brand"><div class="brand-icon">&#10033;</div>Pencarian Citra Kue Tradisional Indonesia</div>
        <div class="nav-tag">CONTENT-BASED IMAGE RETRIEVAL</div>
    </div>
    """,
    unsafe_allow_html=True,
)

hero_copy, hero_visual = st.columns([1.1, 0.9], gap="large")
with hero_copy:
    st.markdown(
        """
        <div class="eyebrow">INDONESIAN TRADITIONAL CAKE DISCOVERY</div>
        <h1 class="hero-title">Pencarian Citra<br><span>Kue Tradisional</span><br>Indonesia.</h1>
        <p class="hero-description">
            Jelajahi kekayaan kuliner Nusantara melalui teknologi pencarian gambar berbasis
            sistem image retrieval. Unggah foto dan temukan kue dengan visual paling mirip.
        </p>
        <p style="color:#777;font-size:11px;font-weight:700;margin-top:22px;">
            &#10033; COMPUTER VISION &nbsp;&nbsp; &#10033; DEEP LEARNING &nbsp;&nbsp; &#10033; IMAGE RETRIEVAL
        </p>
        """,
        unsafe_allow_html=True,
    )
with hero_visual:
    st.markdown('<div class="hero-visual">&#127856;</div>', unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

left_column, right_column = st.columns([5, 7], gap="large")
with left_column:
    st.markdown(
        """
        <div class="section-number">01 &mdash; CITRA KUERI</div>
        <div class="section-title">Mulai Pencarian</div>
        <div class="section-description">Unggah foto kue tradisional yang ingin Anda identifikasi.</div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Unggah gambar Anda di sini",
        type=["jpg", "jpeg", "png", "webp"],
        key="query_image",
    )
    query_image = None
    if uploaded_file is not None:
        query_image = Image.open(uploaded_file).convert("RGB")
        st.image(query_image, caption="Gambar kueri", width="stretch")

    search_clicked = st.button(
        "Temukan Kue Serupa",
        type="primary",
        width="stretch",
    )

with right_column:
    st.markdown(
        """
        <div class="section-number">02 &mdash; HASIL IDENTIFIKASI</div>
        <div class="section-title">Hasil Pencarian</div>
        <div class="section-description">
            Model mengekstrak representasi fitur untuk mencari kesamaan visual.
        </div>
        <div style="margin:22px 0 12px;">
            <strong style="font-size:17px;">Kemiripan Visual Terdekat</strong><br>
            <span style="font-size:11px;color:#929090;">
                Lima citra galeri dengan kemiripan fitur tertinggi (FAISS Inner Product)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if search_clicked:
        if query_image is None:
            st.session_state.pop("search_result", None)
            st.warning("Silakan unggah gambar terlebih dahulu.")
        else:
            model, index, galeri_paths, galeri_labels = load_retrieval_resources()
            with st.spinner("Mencari gambar yang paling mirip..."):
                result_info, result_gallery = cari_kue(
                    query_image,
                    model,
                    index,
                    galeri_paths,
                    galeri_labels,
                )
            st.session_state["search_result"] = (result_info, result_gallery)

    search_result = st.session_state.get("search_result")
    if search_result is None:
        st.info("Unggah gambar lalu pilih **Temukan Kue Serupa** untuk melihat hasil.")
    else:
        result_info, result_gallery = search_result
        st.markdown(
            f'<div class="prediction-card">{result_info}</div>',
            unsafe_allow_html=True,
        )
        gallery_columns = st.columns(3)
        for result_number, (image_path, caption) in enumerate(result_gallery):
            with gallery_columns[result_number % len(gallery_columns)]:
                st.image(image_path, caption=caption, width="stretch")

st.markdown(
    """
    <div class="footer-card">
        <div style="color:#d92d35;font-size:10px;font-weight:800;letter-spacing:2px;">
            POWERED BY DEEP LEARNING MODEL
        </div>
        <div style="font-size:15px;font-weight:800;margin-top:7px;">DINOv2 ViT-S/14</div>
        <div style="color:#8b7777;font-size:11px;margin-top:5px;">
            Skenario Eksperimen: Skenario 3
        </div>
        <div style="margin-top:22px;padding-top:18px;border-top:1px solid #eee;font-size:11px;">
            <strong>Pencarian Citra Kue Tradisional Indonesia</strong> &mdash;
            Indonesian Traditional Cake Discovery<br>
            Powered by DINOv2 &middot; FAISS &middot; Computer Vision
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
