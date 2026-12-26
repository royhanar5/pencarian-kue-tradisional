
import os
import sys
import time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import timm
import cv2
import faiss
import gradio as gr
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import train_test_split
import kagglehub

# ============================================================
# 1. SETUP PATH & DATASET LOKAL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

print("Memeriksa dataset Kue Indonesia...")

DATA_ROOT = BASE_DIR / "dataset"
TRAIN_ROOT = DATA_ROOT / "train"
VAL_ROOT = DATA_ROOT / "validation"
TEST_ROOT = DATA_ROOT / "test"

if not TRAIN_ROOT.exists():
    raise FileNotFoundError(
        f"Folder dataset training tidak ditemukan: {TRAIN_ROOT}"
    )

print(f"Dataset siap digunakan: {DATA_ROOT}")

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
# 2. LOAD GALLERY METADATA
# ============================================================

gallery_path = OUT_DIR / "runs" / "gallery.csv"

if not gallery_path.exists():
    raise FileNotFoundError(
        f"Metadata galeri tidak ditemukan: {gallery_path}"
    )

gallery_df = pd.read_csv(gallery_path)

galeri_paths = [
    str(BASE_DIR / Path(p))
    for p in gallery_df["path"].tolist()
]

galeri_labels = gallery_df["label"].tolist()

train_df = pd.DataFrame({
    "path": galeri_paths,
    "label": galeri_labels
})

CLASSES = sorted(set(galeri_labels))
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}

if not all(Path(p).exists() for p in galeri_paths):
    raise FileNotFoundError("Ada gambar pada metadata galeri yang tidak ditemukan.")

print(f"Jumlah gambar galeri: {len(galeri_paths)}")
print(f"Jumlah kategori: {len(CLASSES)}")
print(f"Kategori: {CLASSES}")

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


# ============================================================
# 4. LOAD MODEL & INDEX
# ============================================================

pilihan_model = ('Skenario 3', 'DINOv2 ViT-S/14')
model_name = 'vit_small_patch14_dinov2.lvd142m'

# Memuat model menggunakan bobot pretrained lokal
weights_path = BASE_DIR / 'weights' / 'dinov2_vit_small_pretrained.pth'

print(f"Memuat model {pilihan_model[1]} dari bobot lokal...")

if not weights_path.exists():
    raise FileNotFoundError(
        f"Bobot model tidak ditemukan: {weights_path}"
    )

model = timm.create_model(
    model_name,
    pretrained=False,
    num_classes=0,
    img_size=IMG_SIZE
)

state_dict = torch.load(
    weights_path,
    map_location=DEVICE
)

model.load_state_dict(state_dict, strict=True)

model = model.eval().to(DEVICE)

print("Model DINOv2 berhasil dimuat dari bobot lokal.")

# Memuat bobot fine-tuning lokal jika tersedia
finetune_path = BASE_DIR / 'weights' / 'Skenario3_DINOv2.pt'

if finetune_path.exists():
    print(f"Memuat bobot fine-tuning lokal: {finetune_path}")

    state_dict = torch.load(
        finetune_path,
        map_location=DEVICE
    )

    state_dict = {
        k: v for k, v in state_dict.items()
        if 'head' not in k
    }

    model.load_state_dict(state_dict, strict=False)
else:
    print("Menggunakan fitur representasi dasar (pre-trained baseline).")


# ============================================================
# 5. LOAD INDEX FAISS
# ============================================================

t_tag = "Skenario3_DINOv2"
index_path = OUT_DIR / 'runs' / f'{t_tag}.faiss'
gallery_path = OUT_DIR / 'runs' / 'gallery.csv'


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


# Memastikan metadata galeri tersedia
if not gallery_path.exists():
    raise FileNotFoundError(
        f"Metadata galeri tidak ditemukan: {gallery_path}"
    )

print(f"Menggunakan metadata galeri: {gallery_path}")


# Memuat indeks FAISS
if index_path.exists():

    index = faiss.read_index(str(index_path))

    if index.ntotal == len(galeri_paths):
        print("Indeks FAISS cocok. Menggunakan indeks tersimpan.")

    else:
        print("Jumlah vektor FAISS tidak cocok.")
        print("Membangun ulang indeks...")

        gal_embeddings = embed_all(model, galeri_paths)

        index = faiss.IndexFlatIP(gal_embeddings.shape[1])
        index.add(gal_embeddings)

        faiss.write_index(index, str(index_path))

        print("Indeks FAISS berhasil diperbarui.")

else:
    print("Indeks FAISS belum tersedia.")
    print("Membangun indeks baru...")

    gal_embeddings = embed_all(model, galeri_paths)

    index = faiss.IndexFlatIP(gal_embeddings.shape[1])
    index.add(gal_embeddings)

    faiss.write_index(index, str(index_path))

    print("Indeks FAISS berhasil disimpan.")


assert index.ntotal == len(galeri_paths), (
    "Jumlah indeks dan galeri tidak cocok!"
)

print(f"Jumlah vektor FAISS: {index.ntotal}")
print("Model dan indeks siap digunakan.")


# ============================================================
# 5. CBIR FUNCTION
# ============================================================
def cari_kue(input_img):
    if input_img is None:
        return "Silakan unggah gambar terlebih dahulu.", []

    pil_img = Image.fromarray(input_img).convert('RGB')
    pil_img = apply_clahe(pil_img)

    tensor_img = TF_EVAL(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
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
# 6. GRADIO CUSTOM CSS - MODERN RED & WHITE DESIGN
# ============================================================
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

:root {
    color-scheme: light !important;
    --body-background-fill: #ffffff !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #fafafa !important;
    --block-background-fill: #ffffff !important;
    --input-background-fill: #ffffff !important;
    --panel-background-fill: #ffffff !important;
    --border-color-primary: #eeeeee !important;
    --border-color-accent: #f0cccc !important;
    --body-text-color: #211d1e !important;
    --block-label-text-color: #333333 !important;
}

html, body, .gradio-container, .gradio-container main, .gradio-container .main {
    background: #ffffff !important;
    color: #211d1e !important;
    color-scheme: light !important;
}

body { margin: 0; }

.gradio-container {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    max-width: 1500px !important;
    min-height: 100vh !important;
    padding: 0 5% 35px !important;
    margin: auto !important;
}

footer { display: none !important; }

.navbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 25px 0; border-bottom: 1px solid #f0eded; margin-bottom: 40px;
}

.brand {
    display: flex; align-items: center; gap: 11px; font-size: 15px;
    font-weight: 800; letter-spacing: -0.5px; color: #211d1e;
}

.brand-icon {
    width: 38px; height: 38px; display: flex; align-items: center;
    justify-content: center; background: #d92d35; color: #ffffff;
    border-radius: 12px; font-size: 20px;
}

.nav-tag {
    color: #d92d35; background: #fff4f3; border-radius: 30px;
    padding: 9px 16px; font-size: 11px; font-weight: 800; letter-spacing: 1px;
}

.hero {
    display: grid; grid-template-columns: 1.1fr .9fr; gap: 45px;
    align-items: center; padding: 15px 0 45px;
}

.eyebrow {
    color: #d92d35; font-size: 11px; font-weight: 800;
    letter-spacing: 2.5px; text-transform: uppercase; margin-bottom: 20px;
}

.hero-title {
    font-size: clamp(32px, 4.5vw, 56px); line-height: 1.12;
    font-weight: 800; letter-spacing: -3px; color: #211d1e; margin: 0;
}

.hero-title span {
    color: #d92d35; font-family: 'DM Serif Display', serif;
    font-weight: 400; font-style: italic; letter-spacing: -1px;
}

.hero-description {
    color: #858080; max-width: 480px; font-size: 14px; line-height: 1.9; margin-top: 23px;
}

.hero-visual {
    min-height: 290px; position: relative; background: #fff1ef;
    border-radius: 45% 45% 35% 35%; display: flex; align-items: center;
    justify-content: center; overflow: hidden;
}

.hero-visual:before {
    content: ""; position: absolute; width: 240px; height: 240px;
    border: 1px solid rgba(217,45,53,.2); border-radius: 50%;
}

.hero-visual:after {
    content: "TRADITIONAL"; position: absolute; bottom: 30px;
    font-size: 10px; font-weight: 800; letter-spacing: 5px; color: #b96b6c;
}

.hero-emoji { font-size: 125px; z-index: 1; filter: drop-shadow(0 15px 15px rgba(100,30,30,.12)); }

.section-divider { border-top: 1px solid #f0eded; margin: 5px 0 35px; }

.content-heading { margin-bottom: 20px; }

.content-heading .number {
    color: #d92d35; font-size: 11px; font-weight: 800; letter-spacing: 2px;
}

.content-heading h2 { font-size: 26px; font-weight: 800; letter-spacing: -1px; color: #211d1e; margin: 8px 0; }

.content-heading p { color: #858080; font-size: 13px; }

.gradio-container .block, .gradio-container .form, .gradio-container .wrap,
.gradio-container .panel, .gradio-container .gallery, .gradio-container .image-container,
.gradio-container .image-container > div {
    background-color: #ffffff !important; color: #211d1e !important;
    border-color: #eeeeee !important; box-shadow: none !important;
}

.gradio-container input, .gradio-container textarea, .gradio-container select {
    background: #ffffff !important; color: #252525 !important;
    border: 1px solid #e9e5e5 !important; border-radius: 12px !important; box-shadow: none !important;
}

.upload-area {
    --block-label-background-fill: #f1f5f9;
    --block-label-text-color: #334155;
    --block-label-border-color: #e2e8f0;
    --block-label-shadow: none;
    background: #f8fafc !important; border: 1px solid #e2e8f0 !important;
    border-radius: 16px !important; overflow: hidden; min-height: 350px !important;
}

.upload-area > div, .upload-area .wrap, .upload-area .image-container {
    background: transparent !important; border: 0 !important;
}

.upload-area:hover { border-color: #d92d35 !important; background: #ffffff !important; }

.upload-area button {
    background: #ffffff !important; color: #475569 !important;
    border: 1px solid #e2e8f0 !important; border-radius: 10px !important;
}

.search-button, .search-button button {
    background: #d92d35 !important; color: #ffffff !important; border: none !important;
    border-radius: 13px !important; font-weight: 800 !important; font-size: 14px !important;
    min-height: 53px !important; box-shadow: 0 8px 20px rgba(217,45,53,.17); transition: .25s ease !important;
}

.search-button:hover, .search-button button:hover {
    background: #a91f28 !important; color: #ffffff !important; transform: translateY(-2px);
}

.prediction-area input {
    border: 1px solid #f0d6d5 !important; min-height: 60px !important;
    font-size: 20px !important; font-weight: 800 !important; color: #d92d35 !important;
}

.gallery-area, .gallery-area > div, .gallery-area .grid-wrap, .gallery-area .gallery {
    background: #ffffff !important; color: #333333 !important; border-color: #eeeeee !important;
    border-radius: 18px !important; box-shadow: none !important;
}

.gallery-area { height: 350px !important; min-height: 350px !important; overflow: hidden !important; }
.gallery-area img { border-radius: 12px !important; object-fit: cover !important; }
.gallery-area .caption-label {
    background: #d92d35 !important; color: #ffffff !important;
    border-color: #ffffff !important; border-radius: 8px !important;
    font-weight: 800 !important; box-shadow: 0 2px 8px rgba(0, 0, 0, .35) !important;
}

@media(max-width: 850px) {
    .hero { grid-template-columns: 1fr; gap: 25px; }
    .hero-visual { min-height: 230px; }
    .hero-title { letter-spacing: -2px; }
    .navbar { margin-bottom: 30px; }
    .gradio-container { padding: 0 18px 25px !important; }
}
"""

# ============================================================
# 7. BUILD GRADIO INTERFACE
# ============================================================
with gr.Blocks() as demo:

    # NAVBAR
    gr.HTML("""
    <div class="navbar">
        <div class="brand">
            <div class="brand-icon">✳</div>
            Pencarian Citra Kue Tradisional Indonesia
        </div>
        <div class="nav-tag">
            CONTENT-BASED IMAGE RETRIEVAL
        </div>
    </div>
    """)

    # HERO SECTION
    gr.HTML("""
    <div class="hero">
        <div>
            <div class="eyebrow">INDONESIAN TRADITIONAL CAKE DISCOVERY</div>
            <h1 class="hero-title">Pencarian Citra<br><span>Kue Tradisional</span><br>Indonesia.</h1>
            <p class="hero-description">
                Jelajahi kekayaan kuliner Nusantara melalui teknologi pencarian gambar berbasis
                Sistem Image Retrieval. Unggah foto dan temukan kue dengan visual paling mirip.
            </p>
            <div style="display:flex; gap:20px; flex-wrap:wrap; margin-top:25px; font-size:11px; color:#777777; font-weight:700;">
                <span>✳ COMPUTER VISION</span>
                <span>✳ DEEP LEARNING</span>
                <span>✳ IMAGE RETRIEVAL</span>
            </div>
        </div>
        <div class="hero-visual">
            <div class="hero-emoji">🍰</div>
        </div>
    </div>
    <div class="section-divider"></div>
    """)

    # INPUT AND RESULTS
    with gr.Row(equal_height=True):
        with gr.Column(scale=5):
            gr.HTML("""
            <div class="content-heading">
                <div class="number">01 — CITRA KUERI</div>
                <h2>Mulai Pencarian</h2>
                <p>Unggah foto kue tradisional yang ingin Anda identifikasi.</p>
            </div>
            """)
            input_box = gr.Image(label="Unggah gambar Anda di sini", type="numpy", height=350, sources=["upload"], elem_classes="upload-area")
            btn = gr.Button("✳  Temukan Kue Serupa", variant="primary", elem_classes="search-button")

        with gr.Column(scale=7):
            gr.HTML("""
            <div class="content-heading">
                <div class="number">02 — HASIL IDENTIFIKASI</div>
                <h2>Hasil Pencarian</h2>
                <p>Model mengekstrak representasi fitur untuk mencari kesamaan visual.</p>
            </div>
            """)
            output_text = gr.Textbox(label="Kategori Kue Terprediksi", interactive=False, placeholder="Menunggu gambar untuk dianalisis...", elem_classes="prediction-area")
            
            gr.HTML("""
            <div style="margin:25px 0 12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:17px; font-weight:800; color:#211d1e;">Kemiripan Visual Terdekat</div>
                    <div style="font-size:11px; color:#929090; margin-top:5px;">Lima citra galeri dengan kemiripan fitur tertinggi (Jarak FAISS L2/Inner Product)</div>
                </div>
                <span style="font-size:10px; font-weight:800; color:#d92d35; background:#fff1f0; padding:8px 13px; border-radius:20px;">TOP 05 RESULTS</span>
            </div>
            """)
            output_gallery = gr.Gallery(label="Visual similarity", columns=3, height=350, object_fit="cover", elem_classes="gallery-area")

    # MODEL INFORMATION FOOTER
    gr.HTML(f"""
    <div style="background:#fff5f4; border-radius:17px; padding:22px 25px; margin-top:40px; display:flex; justify-content:space-between; align-items:center; gap:15px; flex-wrap:wrap;">
        <div>
            <div style="color:#d92d35; font-size:10px; font-weight:800; letter-spacing:2px;">POWERED BY DEEP LEARNING MODEL</div>
            <div style="color:#292323; font-size:15px; font-weight:800; margin-top:7px;">{pilihan_model[1]}</div>
            <div style="color:#8b7777; font-size:11px; margin-top:5px;">Skenario Eksperimen: {pilihan_model[0]}</div>
        </div>
        <div style="font-size:27px; color:#d92d35;">✳</div>
    </div>
    <div style="margin-top: 45px; padding: 28px 0; border-top: 1px solid #eee; display: flex; justify-content: space-between; gap: 15px; color: #999999; font-size: 11px; flex-wrap: wrap;">
        <div>
            <strong style="color:#211d1e;">Pencarian Citra Kue Tradisional Indonesia</strong>
            <span style="color:#d92d35;"> — Indonesian Traditional Cake Discovery</span>
        </div>
        <div style="color:#211d1e;">Powered by <span style="color:#d92d35;">DINOv2 · FAISS · Computer Vision</span></div>
    </div>
    """)

    btn.click(fn=cari_kue, inputs=input_box, outputs=[output_text, output_gallery])

if __name__ == "__main__":
    # Menjalankan Gradio secara lokal
    import os

demo.launch(
    css=custom_css,
    server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
    server_port=int(os.environ.get("PORT", 7860))
)