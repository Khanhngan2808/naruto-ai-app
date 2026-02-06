
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(page_title="Hệ Thống Nhãn Thuật AI", page_icon="🍥", layout="wide")

st.markdown("""<style>
    .stApp { background-color: #1a1a1a; color: #ff9800; }
    h1, h2 { color: #ff4500 !important; text-shadow: 2px 2px #000000; }
    .stButton>button { background-color: #ff4500; color: white; border-radius: 10px; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/c/c9/Naruto_logo.svg", width=150)
    st.title("🍥 Nhẫn Giả: Khanh Xuân")
    st.info("Cấp bậc: Thượng Nhẫn (Jonin)")

st.title("👁️ HỆ THỐNG NHÃN THUẬT - PHÂN BIỆT NGƯỜI")
model = tf.keras.models.load_model("human_model.h5")

img_file = st.camera_input("Quét Chakra đối tượng")
if not img_file:
    img_file = st.file_uploader("Hoặc tải cuộn giấy ảnh", type=['jpg','png'])

if img_file:
    img = Image.open(img_file).convert('RGB').resize((150, 150))
    st.image(img, width=300)
    x = np.expand_dims(np.array(img)/255.0, axis=0)
    res = model.predict(x)
    if res[0] > 0.5:
        st.success("✅ PHÁT HIỆN: ĐÂY LÀ CON NGƯỜI!")
        st.balloons()
    else:
        st.error("❌ CẢNH BÁO: ĐÂY LÀ VẬT THỂ LẠ!")
    