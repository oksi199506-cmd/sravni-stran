from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from simsearch.engine import SearchEngine

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Поиск похожих изображений", layout="wide")


@st.cache_resource
def load_engine() -> SearchEngine:
    return SearchEngine(
        db_csv=ROOT / "data" / "db.csv",
        kmeans_path=ROOT / "data" / "kmeans.pkl",
        root_dir=ROOT,
    )


st.title("Поиск похожих изображений")
st.caption("SIFT · BoW · MiniBatch K-Means · косинусное расстояние")

try:
    engine = load_engine()
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(f"Поисковая база не готова: {error}")
    st.info("Выполните шаги подготовки данных и индексации из README.md.")
    st.stop()

uploaded_file = st.file_uploader(
    "Загрузите изображение",
    type=["png", "jpg", "jpeg", "webp", "tiff"],
)
k = st.slider("Количество похожих изображений (K)", min_value=1, max_value=20, value=5)

if uploaded_file is not None:
    try:
        with Image.open(uploaded_file) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        left, right = st.columns([1, 2])
        with left:
            st.image(image, caption="Исходное изображение", use_container_width=True)

        results = engine.search(image, k=k)
        with right:
            st.subheader(f"Результаты поиска: {len(results)}")
            if not results:
                st.warning("На изображении не удалось обнаружить ключевые точки SIFT.")
            else:
                columns = st.columns(min(5, len(results)))
                for index, result in enumerate(results):
                    image_path = Path(str(result["path"]))
                    if not image_path.is_file():
                        st.warning(f"Файл из индекса не найден: {image_path}")
                        continue
                    with columns[index % len(columns)]:
                        st.image(
                            str(image_path),
                            caption=f"Сходство: {float(result['similarity']):.3f}",
                            use_container_width=True,
                        )
    except (OSError, ValueError) as error:
        st.error(f"Не удалось обработать изображение: {error}")
